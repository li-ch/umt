/*
 * rw_pingpong.c — umt S1 physics bench (G-A): rc-qp verbs vs kernel TCP on
 * the 200 GbE RoCE link between the two DGX Spark boxes.
 *
 * Modes (client-driven, one TCP control connection per invocation):
 *   lat     — RC send/recv ping-pong RTT, sizes {8B..64KB}, >=1000 reps,
 *             busy-poll or event-poll CQs, inline send when payload fits
 *   bw-w    — one-sided RDMA WRITE bandwidth, sizes {8B..1GB}, >=1000 reps,
 *             depth-limited posting, tail fence + pattern verify via 16B READ
 *   bw-s    — bilateral send/recv bandwidth (receiver byte-count cross-check)
 *   tcp-lat / tcp-bw — same shapes over kernel TCP (TCP_NODELAY)
 *
 * No rdma_cm: QP info (qp_num/psn/rkey/vaddr/gid) is exchanged over the TCP
 * control channel; AH is global (RoCE v2 GID, link-local). NDP for the peer
 * GID must be warm (the run script pings the peer's fe80 GIDs first).
 *
 * Control protocol per point (4-byte words on the TCP connection):
 *   client -> server: params {kind,size,iters,depth,poll,inl}
 *   verbs points:     qp_info exchange; client "GO__"; run;
 *                     client "FIN_"; server "ACK_" (bw-s: 8B byte count
 *                     instead of ACK_; bw-w server is idle through the run)
 *   tcp points:       data flows on the same socket; then FIN_/ACK_ (lat)
 *                     or FIN_/8B-count (bw)
 *
 * Build (NGC pytorch 25.09 container, gcc 13.3):
 *   gcc -O2 -Wall -o rw_pingpong rw_pingpong.c -l:libibverbs.so.1 -lpthread
 *
 * Output format: one JSON line per point plus a metadata line.
 * Bandwidth is reported in decimal GB/s (1e9 bytes/s).
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <errno.h>
#include <unistd.h>
#include <time.h>
#include <signal.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sched.h>

#include <infiniband/verbs.h>

#define CTRL_PORT_DEFAULT 18715
#define BUF_BYTES ((1ULL << 30) + 4096)   /* 1 GiB data + guard/tail area   */
#define CQ_DEPTH 4096
#define MAX_INLINE_CAP 220

enum pkind { P_LAT = 0, P_BW_W = 1, P_BW_S = 2, P_TCP_LAT = 3, P_TCP_BW = 4, P_END = 9 };

struct params {
    uint32_t kind;
    uint32_t size;
    uint32_t iters;
    uint32_t depth;
    uint32_t poll;   /* 0 = busy, 1 = event */
    uint32_t inl;    /* effective inline bytes (lat only) */
};

struct qp_info {
    uint32_t qp_num;
    uint32_t psn;
    uint32_t rkey;
    uint32_t gid_index;
    uint64_t vaddr;
    uint8_t gid[16];
};

struct args {
    char role[16], peer[64], dev[64], out[512];
    char run[128], lat_sizes[256], bw_sizes[256];
    int port, gid_index, cpu, poll;
    uint32_t iters, depth, inline_cap;
};

/* ------------------------------------------------------------------ util */

static void die(const char *msg)
{
    fprintf(stderr, "FATAL: %s (%s)\n", msg, strerror(errno));
    exit(1);
}

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void ts_iso(char *dst, size_t cap)
{
    struct timespec ts;
    struct tm tm;
    clock_gettime(CLOCK_REALTIME, &ts);
    gmtime_r(&ts.tv_sec, &tm);
    strftime(dst, cap, "%Y-%m-%dT%H:%M:%SZ", &tm);
}

static int mtu_bytes(enum ibv_mtu m)
{
    switch (m) {
    case IBV_MTU_256: return 256;
    case IBV_MTU_512: return 512;
    case IBV_MTU_1024: return 1024;
    case IBV_MTU_2048: return 2048;
    case IBV_MTU_4096: return 4096;
    default: return 0;
    }
}

/* xorshift64* pattern; deterministic on both ends from a fixed seed */
static uint64_t xs64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x * 11400714819323198485ULL;
}

static void fill_pattern(void *buf, size_t nbytes)
{
    uint64_t *p = buf;
    size_t n = nbytes / 8;
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; i++)
        p[i] = xs64(&s);
}

static bool check_pattern(const void *buf, size_t byte_off, size_t nbytes)
{
    const uint64_t *p = buf;
    size_t b = byte_off / 8, n = nbytes / 8;
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < b; i++)
        (void)xs64(&s);
    for (size_t i = 0; i < n; i++)
        if (p[i] != xs64(&s))
            return false;
    return true;
}

/* ------------------------------------------------------------ tcp utils */

static int tcp_listen_port(int port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) die("socket");
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&a, sizeof a)) die("bind");
    if (listen(fd, 4)) die("listen");
    return fd;
}

static void tcp_tune(int fd)
{
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    int buf = 16 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof buf);
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof buf);
    struct timeval tv = { .tv_sec = 900, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}

static int tcp_connect_peer(const char *ip, int port)
{
    for (int attempt = 0; attempt < 60; attempt++) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) die("socket");
        struct sockaddr_in a;
        memset(&a, 0, sizeof a);
        a.sin_family = AF_INET;
        inet_pton(AF_INET, ip, &a.sin_addr);
        a.sin_port = htons((uint16_t)port);
        if (connect(fd, (struct sockaddr *)&a, sizeof a) == 0) {
            tcp_tune(fd);
            return fd;
        }
        close(fd);
        usleep(500 * 1000);
    }
    die("connect to peer");
    return -1;
}

static int rd_all(int fd, void *buf, size_t n)
{
    uint8_t *p = buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int wr_all(int fd, const void *buf, size_t n)
{
    const uint8_t *p = buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r <= 0) return -1;
        sent += (size_t)r;
    }
    return 0;
}

/* ------------------------------------------------------------- verbs ctx */

struct vres {
    struct ibv_device **dev_list;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_mr *mr;
    void *buf;                 /* pattern-filled, registered */
    size_t buflen;
    struct ibv_cq *scq, *rcq;
    struct ibv_comp_channel *sch, *rch;
    int gid_index;
    uint8_t gid[16];
    uint32_t lkey, rkey;
    uint64_t vaddr;
    struct ibv_device_attr dattr;
    struct ibv_port_attr pattr;
    int port;
    char devname[64];
};

static struct vres V;

static void verbs_init(const char *devname, int gid_override)
{
    int n = 0;
    V.dev_list = ibv_get_device_list(&n);
    if (!V.dev_list || n == 0) die("no ibv devices");
    struct ibv_device *dev = NULL;
    for (int i = 0; i < n; i++)
        if (!strcmp(ibv_get_device_name(V.dev_list[i]), devname))
            dev = V.dev_list[i];
    if (!dev) { fprintf(stderr, "device %s not found\n", devname); exit(1); }
    snprintf(V.devname, sizeof V.devname, "%s", devname);
    V.ctx = ibv_open_device(dev);
    if (!V.ctx) die("ibv_open_device");
    if (ibv_query_device(V.ctx, &V.dattr)) die("ibv_query_device");
    V.port = 1;
    if (ibv_query_port(V.ctx, (uint8_t)V.port, &V.pattr)) die("ibv_query_port");

    int idx = -1;
    union ibv_gid g, best;
    memset(&best, 0, sizeof best);
    for (int i = 0; i < V.pattr.gid_tbl_len; i++) {
        if (ibv_query_gid(V.ctx, (uint8_t)V.port, i, &g)) continue;
        if (g.raw[0] == 0xfe && g.raw[1] == 0x80) { idx = i; best = g; }
    }
    if (gid_override >= 0) {
        idx = gid_override;
        if (ibv_query_gid(V.ctx, (uint8_t)V.port, idx, &best)) die("ibv_query_gid(override)");
    }
    if (idx < 0) { fprintf(stderr, "no link-local gid found\n"); exit(1); }
    V.gid_index = idx;
    memcpy(V.gid, best.raw, 16);

    V.pd = ibv_alloc_pd(V.ctx);
    if (!V.pd) die("ibv_alloc_pd");
    V.buflen = BUF_BYTES;
    V.buf = malloc(V.buflen);
    if (!V.buf) die("malloc 1GiB");
    fill_pattern(V.buf, V.buflen & ~7ULL);
    V.mr = ibv_reg_mr(V.pd, V.buf, V.buflen,
                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                      IBV_ACCESS_REMOTE_READ);
    if (!V.mr) die("ibv_reg_mr");
    V.lkey = V.mr->lkey;
    V.rkey = V.mr->rkey;
    V.vaddr = (uint64_t)(uintptr_t)V.buf;
    V.sch = ibv_create_comp_channel(V.ctx);
    V.rch = ibv_create_comp_channel(V.ctx);
    if (!V.sch || !V.rch) die("comp_channel");
    V.scq = ibv_create_cq(V.ctx, CQ_DEPTH, NULL, V.sch, 0);
    V.rcq = ibv_create_cq(V.ctx, CQ_DEPTH, NULL, V.rch, 0);
    if (!V.scq || !V.rcq) die("create_cq");
}

static int wait_wc(struct ibv_cq *cq, struct ibv_comp_channel *ch, int ev,
                   struct ibv_wc *wc)
{
    int n;
    if (!ev) {
        while ((n = ibv_poll_cq(cq, 1, wc)) == 0)
            ;
        return n < 0 ? -1 : 0;
    }
    ibv_req_notify_cq(cq, 0);
    for (;;) {
        n = ibv_poll_cq(cq, 1, wc);
        if (n > 0) return 0;
        if (n < 0) return -1;
        struct ibv_cq *evcq;
        void *evctx;
        if (ibv_get_cq_event(ch, &evcq, &evctx)) return -1;
        ibv_ack_cq_events(evcq, 1);
        ibv_req_notify_cq(evcq, 0);
    }
}

static struct ibv_qp *make_qp(uint32_t depth, uint32_t max_inline)
{
    struct ibv_qp_init_attr ia;
    memset(&ia, 0, sizeof ia);
    ia.send_cq = V.scq;
    ia.recv_cq = V.rcq;
    ia.qp_type = IBV_QPT_RC;
    ia.cap.max_send_wr = depth + 32;
    ia.cap.max_recv_wr = depth + 32;
    ia.cap.max_send_sge = 4;
    ia.cap.max_recv_sge = 4;
    ia.cap.max_inline_data = max_inline;
    return ibv_create_qp(V.pd, &ia);
}

static int qp_init(struct ibv_qp *qp)
{
    struct ibv_qp_attr a;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_INIT;
    a.pkey_index = 0;
    a.port_num = (uint8_t)V.port;
    a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                        IBV_ACCESS_REMOTE_READ;
    return ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
                                 IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
}

static enum ibv_mtu path_mtu_for(const struct vres *v)
{
    /* follow the port's active MTU (owner can raise the link MTU; RDMA
     * active_mtu tracks it, capped at the HCA's max_mtu) */
    return v->pattr.active_mtu;
}

static int qp_rtr(struct ibv_qp *qp, const struct qp_info *ri)
{
    struct ibv_qp_attr a;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = path_mtu_for(&V);
    a.dest_qp_num = ri->qp_num;
    a.rq_psn = ri->psn;
    a.max_dest_rd_atomic = 16;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    memcpy(a.ah_attr.grh.dgid.raw, ri->gid, 16);
    a.ah_attr.grh.sgid_index = (uint8_t)V.gid_index;
    a.ah_attr.grh.hop_limit = 1;
    a.ah_attr.dlid = 0;
    a.ah_attr.sl = 0;
    a.ah_attr.port_num = (uint8_t)V.port;
    return ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                 IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                 IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
}

static int qp_rts(struct ibv_qp *qp, uint32_t psn)
{
    struct ibv_qp_attr a;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 14;
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.sq_psn = psn;
    a.max_rd_atomic = 16;
    return ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT |
                                 IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                 IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
}

static void xchg_qp(int sock, struct qp_info *mine, struct qp_info *theirs)
{
    if (wr_all(sock, mine, sizeof *mine) || rd_all(sock, theirs, sizeof *theirs)) {
        fprintf(stderr, "qp_info exchange failed\n");
        exit(1);
    }
}

static void ctrl_send(int sock, const char *word)
{
    if (wr_all(sock, word, 4)) die("ctrl send");
}

static void ctrl_expect(int sock, const char *word)
{
    char b[8] = {0};
    if (rd_all(sock, b, 4)) die("ctrl recv");
    if (memcmp(b, word, 4)) {
        fprintf(stderr, "ctrl mismatch: got %.4s want %.4s\n", b, word);
        exit(1);
    }
}

/* shared verbs point setup: QP created, info exchanged, walked to RTS */
static struct ibv_qp *point_qp(int sock, const struct params *p,
                               struct qp_info *remote)
{
    struct ibv_qp *qp = make_qp(p->depth ? p->depth : 8, MAX_INLINE_CAP);
    if (!qp) die("ibv_create_qp");
    if (qp_init(qp)) die("qp INIT");

    uint32_t psn = (uint32_t)(now_ns() & 0xffffff);
    struct qp_info mine;
    memset(&mine, 0, sizeof mine);
    mine.qp_num = qp->qp_num;
    mine.psn = psn;
    mine.rkey = V.rkey;
    mine.gid_index = (uint32_t)V.gid_index;
    mine.vaddr = V.vaddr;
    memcpy(mine.gid, V.gid, 16);

    xchg_qp(sock, &mine, remote);
    if (qp_rtr(qp, remote)) die("qp RTR");
    if (qp_rts(qp, psn)) die("qp RTS");
    return qp;
}

/* ------------------------------------------------------------- run modes */

static int run_lat_client(int sock, const struct params *p, double *rtt_us)
{
    int ev = (int)p->poll;
    struct qp_info remote;
    struct ibv_qp *qp = point_qp(sock, p, &remote);
    ctrl_send(sock, "GO__");

    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = V.vaddr;
    sg.length = p->size;
    sg.lkey = V.lkey;

    struct ibv_recv_wr rr;
    struct ibv_recv_wr *bad_rr = NULL;
    memset(&rr, 0, sizeof rr);
    rr.wr_id = 0x1100;
    rr.sg_list = &sg;
    rr.num_sge = 1;

    struct ibv_send_wr sw;
    struct ibv_send_wr *bad_sw = NULL;
    memset(&sw, 0, sizeof sw);
    sw.wr_id = 0x2200;
    sw.opcode = IBV_WR_SEND;
    sw.sg_list = &sg;
    sw.num_sge = 1;
    sw.send_flags = IBV_SEND_SIGNALED |
                    ((p->inl && p->size <= p->inl) ? IBV_SEND_INLINE : 0);

    struct ibv_wc wc;
    uint64_t *rt = calloc(p->iters, sizeof(uint64_t));
    if (!rt) die("calloc");
    int ok = 1;
    for (uint32_t i = 0; i < p->iters; i++) {
        if (ibv_post_recv(qp, &rr, &bad_rr)) { ok = 0; break; }
        uint64_t t0 = now_ns();
        if (ibv_post_send(qp, &sw, &bad_sw)) { ok = 0; break; }
        if (wait_wc(V.scq, V.sch, ev, &wc) || wc.status) { ok = 0; break; }
        if (wait_wc(V.rcq, V.rch, ev, &wc) || wc.status) { ok = 0; break; }
        rt[i] = now_ns() - t0;
    }
    if (ok) {
        /* sanity: echoed first u64 must equal pattern[0] */
        uint64_t s = 0x9e3779b97f4a7c15ULL;
        uint64_t expect = xs64(&s);
        if (*(uint64_t *)V.buf != expect) ok = 0;
    }
    if (ok)
        for (uint32_t i = 0; i < p->iters; i++)
            rtt_us[i] = (double)rt[i] / 1000.0;
    free(rt);
    ctrl_send(sock, "FIN_");
    ctrl_expect(sock, "ACK_");
    ibv_destroy_qp(qp);
    return ok;
}

static int run_lat_server(int sock, const struct params *p)
{
    int ev = (int)p->poll;
    struct qp_info remote;
    struct ibv_qp *qp = point_qp(sock, p, &remote);
    /* arm before GO so nothing can arrive unposted */
    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = V.vaddr;
    sg.length = p->size;
    sg.lkey = V.lkey;
    struct ibv_recv_wr rr;
    struct ibv_recv_wr *bad_rr = NULL;
    memset(&rr, 0, sizeof rr);
    rr.wr_id = 0x1100;
    rr.sg_list = &sg;
    rr.num_sge = 1;
    if (ibv_post_recv(qp, &rr, &bad_rr)) die("post_recv arm");
    ctrl_expect(sock, "GO__");

    struct ibv_send_wr sw;
    struct ibv_send_wr *bad_sw = NULL;
    memset(&sw, 0, sizeof sw);
    sw.wr_id = 0x2200;
    sw.opcode = IBV_WR_SEND;
    sw.sg_list = &sg;
    sw.num_sge = 1;
    sw.send_flags = IBV_SEND_SIGNALED |
                    ((p->inl && p->size <= p->inl) ? IBV_SEND_INLINE : 0);

    struct ibv_wc wc;
    int ok = 1;
    for (uint32_t i = 0; i < p->iters; i++) {
        if (wait_wc(V.rcq, V.rch, ev, &wc) || wc.status) { ok = 0; break; }
        if (ibv_post_recv(qp, &rr, &bad_rr)) { ok = 0; break; }
        if (ibv_post_send(qp, &sw, &bad_sw)) { ok = 0; break; }
        if (wait_wc(V.scq, V.sch, ev, &wc) || wc.status) { ok = 0; break; }
    }
    ctrl_expect(sock, "FIN_");
    ctrl_send(sock, "ACK_");
    ibv_destroy_qp(qp);
    return ok;
}

static int run_bww_client(int sock, const struct params *p,
                          double *bw_per_iter, double *overall_gbps, double *secs)
{
    int ev = (int)p->poll;
    struct qp_info remote;
    struct ibv_qp *qp = point_qp(sock, p, &remote);
    ctrl_send(sock, "GO__");

    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = V.vaddr;
    sg.length = p->size;
    sg.lkey = V.lkey;

    struct ibv_send_wr w;
    struct ibv_send_wr *bad = NULL;
    memset(&w, 0, sizeof w);
    w.wr_id = 0x3300;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &sg;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_SIGNALED;
    w.wr.rdma.remote_addr = remote.vaddr;
    w.wr.rdma.rkey = remote.rkey;

    uint32_t burst = p->depth < p->iters ? p->depth : p->iters;
    for (uint32_t i = 0; i < burst; i++)
        if (ibv_post_send(qp, &w, &bad)) die("post_write burst");

    struct ibv_wc wc;
    uint32_t done = 0;
    uint64_t t_first = 0, t_prev = 0;
    double *dt = calloc(p->iters, sizeof(double));
    int ok = 1;
    while (done < p->iters) {
        if (wait_wc(V.scq, V.sch, ev, &wc) || wc.status) { ok = 0; break; }
        uint64_t t = now_ns();
        if (done == 0) t_first = t;
        else dt[done] = (double)(t - t_prev);
        t_prev = t;
        done++;
        if (done + burst - 1 < p->iters)  /* keep `burst` outstanding */
            if (ibv_post_send(qp, &w, &bad)) { ok = 0; break; }
    }

    if (ok && done == p->iters) {
        /* fence: 16 B READ at the tail (or head when size < 32), then verify */
        uint32_t fence_off = (p->size >= 32) ? (p->size - 16) : 0;
        struct ibv_sge rsg;
        memset(&rsg, 0, sizeof rsg);
        rsg.addr = V.vaddr + V.buflen - 64;
        rsg.length = 16;
        rsg.lkey = V.lkey;
        struct ibv_send_wr rw;
        memset(&rw, 0, sizeof rw);
        rw.wr_id = 0x4400;
        rw.opcode = IBV_WR_RDMA_READ;
        rw.sg_list = &rsg;
        rw.num_sge = 1;
        rw.send_flags = IBV_SEND_SIGNALED;
        rw.wr.rdma.remote_addr = remote.vaddr + fence_off;
        rw.wr.rdma.rkey = remote.rkey;
        if (ibv_post_send(qp, &rw, &bad)) { ok = 0; }
        else if (wait_wc(V.scq, V.sch, ev, &wc) || wc.status) { ok = 0; }
        if (ok && !check_pattern((uint8_t *)V.buf + V.buflen - 64, fence_off, 16)) {
            fprintf(stderr, "pattern verify FAILED at size=%u\n", p->size);
            ok = 0;
        }
        if (ok) {
            double span = (double)(t_prev - t_first);
            if (span <= 0) ok = 0;
            else {
                *secs = span / 1e9;
                *overall_gbps = (double)p->iters * p->size / span; /* bytes/ns = GB/s */
                for (uint32_t i = 1; i < p->iters; i++)
                    bw_per_iter[i] = (double)p->size / dt[i];
            }
        }
    }
    free(dt);
    ctrl_send(sock, "FIN_");
    ctrl_expect(sock, "ACK_");
    ibv_destroy_qp(qp);
    return ok;
}

static int run_bww_server(int sock, const struct params *p)
{
    struct qp_info remote;
    struct ibv_qp *qp = point_qp(sock, p, &remote);
    /* one-sided WRITEs: nothing to post or poll; remote CPU stays idle */
    ctrl_expect(sock, "GO__");
    ctrl_expect(sock, "FIN_");
    ctrl_send(sock, "ACK_");
    ibv_destroy_qp(qp);
    return 1;
}

static int run_bws_client(int sock, const struct params *p,
                          double *bw_per_iter, double *overall_gbps, double *secs)
{
    int ev = (int)p->poll;
    struct qp_info remote;
    struct ibv_qp *qp = point_qp(sock, p, &remote);
    ctrl_send(sock, "GO__");

    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = V.vaddr;
    sg.length = p->size;
    sg.lkey = V.lkey;
    struct ibv_send_wr w;
    struct ibv_send_wr *bad = NULL;
    memset(&w, 0, sizeof w);
    w.wr_id = 0x5500;
    w.opcode = IBV_WR_SEND;
    w.sg_list = &sg;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_SIGNALED;

    uint32_t burst = p->depth < p->iters ? p->depth : p->iters;
    for (uint32_t i = 0; i < burst; i++)
        if (ibv_post_send(qp, &w, &bad)) die("post_send burst");

    struct ibv_wc wc;
    uint32_t done = 0;
    uint64_t t_first = 0, t_prev = 0;
    double *dt = calloc(p->iters, sizeof(double));
    int ok = 1;
    while (done < p->iters) {
        if (wait_wc(V.scq, V.sch, ev, &wc) || wc.status) { ok = 0; break; }
        uint64_t t = now_ns();
        if (done == 0) t_first = t;
        else dt[done] = (double)(t - t_prev);
        t_prev = t;
        done++;
        if (done + burst - 1 < p->iters)
            if (ibv_post_send(qp, &w, &bad)) { ok = 0; break; }
    }

    if (ok && done == p->iters) {
        double span = (double)(t_prev - t_first);
        if (span <= 0) ok = 0;
        else {
            *secs = span / 1e9;
            *overall_gbps = (double)p->iters * p->size / span;
            for (uint32_t i = 1; i < p->iters; i++)
                bw_per_iter[i] = (double)p->size / dt[i];
        }
    }
    free(dt);
    ctrl_send(sock, "FIN_");
    uint64_t peer_bytes = 0;
    if (rd_all(sock, &peer_bytes, 8)) ok = 0;
    if (ok && peer_bytes != (uint64_t)p->iters * p->size) {
        fprintf(stderr, "byte cross-check FAILED: %llu vs %llu\n",
                (unsigned long long)peer_bytes,
                (unsigned long long)(uint64_t)p->iters * p->size);
        ok = 0;
    }
    ibv_destroy_qp(qp);
    return ok;
}

static int run_bws_server(int sock, const struct params *p)
{
    int ev = (int)p->poll;
    struct qp_info remote;
    struct ibv_qp *qp = point_qp(sock, p, &remote);

    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = V.vaddr;
    sg.length = p->size;
    sg.lkey = V.lkey;
    struct ibv_recv_wr rr;
    struct ibv_recv_wr *bad_rr = NULL;
    memset(&rr, 0, sizeof rr);
    rr.wr_id = 0x1100;
    rr.sg_list = &sg;
    rr.num_sge = 1;

    uint32_t posted = p->depth < p->iters ? p->depth : p->iters;
    for (uint32_t i = 0; i < posted; i++)
        if (ibv_post_recv(qp, &rr, &bad_rr)) die("post_recv burst");
    ctrl_expect(sock, "GO__");

    struct ibv_wc wc;
    uint64_t bytes = 0;
    uint32_t recvd = 0;
    int ok = 1;
    while (recvd < p->iters) {
        if (wait_wc(V.rcq, V.rch, ev, &wc) || wc.status) { ok = 0; break; }
        recvd++;
        bytes += wc.byte_len;
        if (posted < p->iters) {
            if (ibv_post_recv(qp, &rr, &bad_rr)) { ok = 0; break; }
            posted++;
        }
    }
    ctrl_expect(sock, "FIN_");
    uint64_t b = ok ? bytes : 0;
    if (wr_all(sock, &b, 8)) ok = 0;
    ibv_destroy_qp(qp);
    return ok;
}

/* tcp modes reuse the control socket as the data socket */

static int run_tcp_lat_client(int sock, const struct params *p, double *rtt_us)
{
    int ok = 1;
    for (uint32_t i = 0; i < p->iters; i++) {
        uint64_t t0 = now_ns();
        if (wr_all(sock, V.buf, p->size)) { ok = 0; break; }
        if (rd_all(sock, V.buf, p->size)) { ok = 0; break; }
        rtt_us[i] = (double)(now_ns() - t0) / 1000.0;
    }
    ctrl_send(sock, "FIN_");
    ctrl_expect(sock, "ACK_");
    return ok;
}

static int run_tcp_lat_server(int sock, const struct params *p)
{
    int ok = 1;
    for (uint32_t i = 0; i < p->iters; i++) {
        if (rd_all(sock, V.buf, p->size)) { ok = 0; break; }
        if (wr_all(sock, V.buf, p->size)) { ok = 0; break; }
    }
    ctrl_expect(sock, "FIN_");
    ctrl_send(sock, "ACK_");
    return ok;
}

static int run_tcp_bw_client(int sock, const struct params *p,
                             double *overall_gbps, double *secs)
{
    uint64_t t0 = now_ns();
    int ok = 1;
    for (uint32_t i = 0; i < p->iters; i++)
        if (wr_all(sock, V.buf, p->size)) { ok = 0; break; }
    uint64_t t1 = now_ns();
    ctrl_send(sock, "FIN_");
    uint64_t peer_bytes = 0;
    if (rd_all(sock, &peer_bytes, 8)) ok = 0;
    if (ok && peer_bytes != (uint64_t)p->iters * p->size) {
        fprintf(stderr, "tcp byte cross-check FAILED\n");
        ok = 0;
    }
    double span = (double)(t1 - t0);
    if (ok && span > 0) {
        *secs = span / 1e9;
        *overall_gbps = (double)p->iters * p->size / span;
    } else ok = 0;
    return ok;
}

static int run_tcp_bw_server(int sock, const struct params *p)
{
    uint64_t total = (uint64_t)p->iters * p->size, got = 0;
    while (got < total) {
        /* exact-size reads: never swallow the FIN_ control word that
         * follows the data stream in the same TCP segment */
        size_t want = total - got;
        if (want > (1 << 20)) want = 1 << 20;
        ssize_t r = recv(sock, V.buf, want, 0);
        if (r <= 0) break;
        got += (uint64_t)r;
    }
    ctrl_expect(sock, "FIN_");
    uint64_t b = (got == total) ? got : 0;
    if (wr_all(sock, &b, 8)) return 0;
    return got == total;
}

/* --------------------------------------------------------------- stats */

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

struct stats { double mean, p50, p99, mn, mx, sd; };

static struct stats stat_of(double *v, size_t n)
{
    struct stats s = {0};
    if (!n) return s;
    double *c = malloc(n * sizeof(double));
    memcpy(c, v, n * sizeof(double));
    qsort(c, n, sizeof(double), cmp_double);
    s.mn = c[0]; s.mx = c[n - 1];
    s.p50 = c[n / 2];
    s.p99 = c[(size_t)(0.99 * (double)(n - 1))];
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += c[i];
    s.mean = sum / (double)n;
    double var = 0;
    for (size_t i = 0; i < n; i++) { double d = c[i] - s.mean; var += d * d; }
    s.sd = n > 1 ? __builtin_sqrt(var / (double)(n - 1)) : 0.0;
    free(c);
    return s;
}

/* --------------------------------------------------------------- client */

static size_t parse_sizes(const char *csv, uint64_t *out, size_t cap)
{
    size_t n = 0;
    const char *p = csv;
    while (*p && n < cap) {
        char *end;
        unsigned long long v = strtoull(p, &end, 0);
        if (end == p) break;
        out[n++] = v;
        p = (*end == ',') ? end + 1 : end;
    }
    return n;
}

static const char *kind_name(uint32_t k)
{
    switch (k) {
    case P_LAT: return "lat";
    case P_BW_W: return "bw-w";
    case P_BW_S: return "bw-s";
    case P_TCP_LAT: return "tcp-lat";
    case P_TCP_BW: return "tcp-bw";
    default: return "?";
    }
}

static bool wants_mode(const struct args *A, const char *mode)
{
    char spaced[192];
    snprintf(spaced, sizeof spaced, ",%s,", A->run);   /* ",lat,bw-w," form */
    char pat[24];
    snprintf(pat, sizeof pat, ",%s,", mode);
    return strstr(spaced, pat) != NULL;
}

static void print_stats_json(FILE *f, const char *key, struct stats s)
{
    fprintf(f, "\"%s\":{\"mean\":%.3f,\"p50\":%.3f,\"p99\":%.3f,\"min\":%.3f,\"max\":%.3f,\"sd\":%.3f}",
            key, s.mean, s.p50, s.p99, s.mn, s.mx, s.sd);
}

static void emit_bw_point(FILE *out, const struct params *p, const char *mode,
                          int poll, int ok, double overall, double secs,
                          double *bwi)
{
    char ts[40];
    ts_iso(ts, sizeof ts);
    fprintf(out, "{\"kind\":\"s1_point\",\"ts\":\"%s\",\"mode\":\"%s\",\"poll\":\"%s\","
                 "\"size\":%u,\"iters\":%u,\"depth\":%u,\"ok\":%d,"
                 "\"gbps_overall\":%.3f,\"secs\":%.3f,",
            ts, mode, poll ? "event" : "busy", p->size, p->iters, p->depth,
            ok, overall, secs);
    if (ok) {
        struct stats s = stat_of(bwi + 1, p->iters - 1);
        print_stats_json(out, "gbps_per_iter", s);
        fprintf(out, "}\n");
    } else {
        fprintf(out, "\"err\":\"point failed\"}\n");
    }
    fflush(out);
}

static int run_client(struct args *A)
{
    int sock = tcp_connect_peer(A->peer, A->port);

    uint64_t lat_sizes[16], bw_sizes[16];
    size_t nlat = parse_sizes(A->lat_sizes, lat_sizes, 16);
    size_t nbw = parse_sizes(A->bw_sizes, bw_sizes, 16);

    char ts[40];
    ts_iso(ts, sizeof ts);
    FILE *out = fopen(A->out, "w");
    if (!out) die("fopen out");
    fprintf(stderr, "client: connected to %s:%d\n", A->peer, A->port);

    fprintf(out, "{\"kind\":\"s1_meta\",\"ts\":\"%s\",\"role\":\"client\",\"dev\":\"%s\","
                 "\"gid_index\":%d,\"active_mtu\":%d,\"max_inline_cap\":%d,\"iters\":%u,"
                 "\"depth\":%u,\"poll\":\"%s\",\"run\":\"%s\",\"buf_bytes\":%llu}\n",
            ts, V.devname, V.gid_index, mtu_bytes(V.pattr.active_mtu),
            MAX_INLINE_CAP, A->iters, A->depth,
            A->poll ? "event" : "busy", A->run,
            (unsigned long long)BUF_BYTES);
    fflush(out);

    int failures = 0;
    struct params p;

    if (wants_mode(A, "lat")) {
        for (size_t i = 0; i < nlat; i++) {
            uint64_t sz = lat_sizes[i];
            uint32_t inl = A->inline_cap;
            if (inl > MAX_INLINE_CAP) inl = MAX_INLINE_CAP;
            if (sz < inl) inl = (uint32_t)sz;
            memset(&p, 0, sizeof p);
            p.kind = P_LAT; p.size = (uint32_t)sz; p.iters = A->iters;
            p.depth = 8; p.poll = (uint32_t)A->poll; p.inl = inl;
            if (wr_all(sock, &p, sizeof p)) die("send params");
            double *rtt = calloc(p.iters, sizeof(double));
            int ok = run_lat_client(sock, &p, rtt);
            ts_iso(ts, sizeof ts);
            fprintf(out, "{\"kind\":\"s1_point\",\"ts\":\"%s\",\"mode\":\"lat\","
                         "\"poll\":\"%s\",\"size\":%llu,\"iters\":%u,\"inline\":%u,"
                         "\"ok\":%d,",
                    ts, A->poll ? "event" : "busy", (unsigned long long)sz,
                    p.iters, inl, ok);
            if (ok) {
                struct stats s = stat_of(rtt, p.iters);
                print_stats_json(out, "rtt_us", s);
                fprintf(out, "}\n");
            } else {
                fprintf(out, "\"err\":\"point failed\"}\n");
                failures++;
            }
            fflush(out);
            free(rtt);
        }
    }

    if (wants_mode(A, "bw-w")) {
        for (size_t i = 0; i < nbw; i++) {
            memset(&p, 0, sizeof p);
            p.kind = P_BW_W; p.size = (uint32_t)bw_sizes[i]; p.iters = A->iters;
            p.depth = A->depth; p.poll = (uint32_t)A->poll; p.inl = 0;
            if (wr_all(sock, &p, sizeof p)) die("send params");
            double *bwi = calloc(p.iters, sizeof(double));
            double overall = 0, secs = 0;
            int ok = run_bww_client(sock, &p, bwi, &overall, &secs);
            emit_bw_point(out, &p, "bw-w", A->poll, ok, overall, secs, bwi);
            if (!ok) failures++;
            free(bwi);
        }
    }

    if (wants_mode(A, "bw-s")) {
        for (size_t i = 0; i < nbw; i++) {
            memset(&p, 0, sizeof p);
            p.kind = P_BW_S; p.size = (uint32_t)bw_sizes[i]; p.iters = A->iters;
            p.depth = A->depth; p.poll = (uint32_t)A->poll; p.inl = 0;
            if (wr_all(sock, &p, sizeof p)) die("send params");
            double *bwi = calloc(p.iters, sizeof(double));
            double overall = 0, secs = 0;
            int ok = run_bws_client(sock, &p, bwi, &overall, &secs);
            emit_bw_point(out, &p, "bw-s", A->poll, ok, overall, secs, bwi);
            if (!ok) failures++;
            free(bwi);
        }
    }

    if (wants_mode(A, "tcp-lat")) {
        for (size_t i = 0; i < nlat; i++) {
            memset(&p, 0, sizeof p);
            p.kind = P_TCP_LAT; p.size = (uint32_t)lat_sizes[i]; p.iters = A->iters;
            if (wr_all(sock, &p, sizeof p)) die("send params");
            double *rtt = calloc(p.iters, sizeof(double));
            int ok = run_tcp_lat_client(sock, &p, rtt);
            ts_iso(ts, sizeof ts);
            fprintf(out, "{\"kind\":\"s1_point\",\"ts\":\"%s\",\"mode\":\"tcp-lat\","
                         "\"size\":%llu,\"iters\":%u,\"ok\":%d,",
                    ts, (unsigned long long)lat_sizes[i], p.iters, ok);
            if (ok) {
                struct stats s = stat_of(rtt, p.iters);
                print_stats_json(out, "rtt_us", s);
                fprintf(out, "}\n");
            } else {
                fprintf(out, "\"err\":\"point failed\"}\n");
                failures++;
            }
            fflush(out);
            free(rtt);
        }
    }

    if (wants_mode(A, "tcp-bw")) {
        for (size_t i = 0; i < nbw; i++) {
            memset(&p, 0, sizeof p);
            p.kind = P_TCP_BW; p.size = (uint32_t)bw_sizes[i]; p.iters = A->iters;
            if (wr_all(sock, &p, sizeof p)) die("send params");
            double overall = 0, secs = 0;
            int ok = run_tcp_bw_client(sock, &p, &overall, &secs);
            ts_iso(ts, sizeof ts);
            fprintf(out, "{\"kind\":\"s1_point\",\"ts\":\"%s\",\"mode\":\"tcp-bw\","
                         "\"size\":%llu,\"iters\":%u,\"ok\":%d,"
                         "\"gbps_overall\":%.3f,\"secs\":%.3f}\n",
                    ts, (unsigned long long)bw_sizes[i], p.iters, ok, overall, secs);
            if (!ok) failures++;
            fflush(out);
        }
    }

    struct params endp;
    memset(&endp, 0, sizeof endp);
    endp.kind = P_END;
    if (wr_all(sock, &endp, sizeof endp)) die("send END");
    fclose(out);
    close(sock);
    fprintf(stderr, "client: done, %d failed points\n", failures);
    return failures ? 1 : 0;
}

/* --------------------------------------------------------------- server */

static int run_server(const struct args *A)
{
    int lfd = tcp_listen_port(A->port);
    fprintf(stderr, "server: listening on %d\n", A->port);
    for (;;) {
        struct sockaddr_in ca;
        socklen_t cl = sizeof ca;
        int sock = accept(lfd, (struct sockaddr *)&ca, &cl);
        if (sock < 0) continue;
        tcp_tune(sock);
        char ip[64];
        inet_ntop(AF_INET, &ca.sin_addr, ip, sizeof ip);
        fprintf(stderr, "server: connection from %s\n", ip);
        for (;;) {
            struct params p;
            if (rd_all(sock, &p, sizeof p)) break;
            if (p.kind == P_END) { fprintf(stderr, "server: END\n"); break; }
            fprintf(stderr, "server: point %s size=%u iters=%u poll=%u\n",
                    kind_name(p.kind), p.size, p.iters, p.poll);
            int ok = 0;
            switch (p.kind) {
            case P_LAT:     ok = run_lat_server(sock, &p); break;
            case P_BW_W:    ok = run_bww_server(sock, &p); break;
            case P_BW_S:    ok = run_bws_server(sock, &p); break;
            case P_TCP_LAT: ok = run_tcp_lat_server(sock, &p); break;
            case P_TCP_BW:  ok = run_tcp_bw_server(sock, &p); break;
            default: break;
            }
            if (!ok) fprintf(stderr, "server: point %s failed\n", kind_name(p.kind));
        }
        close(sock);
    }
    return 0;
}

/* ----------------------------------------------------------------- main */

int main(int argc, char **argv)
{
    signal(SIGPIPE, SIG_IGN);
    struct args A;
    memset(&A, 0, sizeof A);
    A.port = CTRL_PORT_DEFAULT;
    A.gid_index = -1;
    A.cpu = -1;
    A.iters = 1000;
    A.depth = 64;
    A.inline_cap = 220;
    snprintf(A.role, sizeof A.role, "client");
    snprintf(A.dev, sizeof A.dev, "rocep1s0f0");
    snprintf(A.run, sizeof A.run, "lat,bw-w");
    snprintf(A.lat_sizes, sizeof A.lat_sizes, "8,64,512,4096,65536");
    snprintf(A.bw_sizes, sizeof A.bw_sizes,
             "8,64,512,4096,65536,1048576,16777216,67108864,268435456,1073741824");
    snprintf(A.out, sizeof A.out, "s1_out.jsonl");

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--role") && i + 1 < argc) snprintf(A.role, sizeof A.role, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--peer") && i + 1 < argc) snprintf(A.peer, sizeof A.peer, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--dev") && i + 1 < argc) snprintf(A.dev, sizeof A.dev, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) A.port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gid-index") && i + 1 < argc) A.gid_index = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) A.cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--poll") && i + 1 < argc) A.poll = !strcmp(argv[++i], "event");
        else if (!strcmp(argv[i], "--run") && i + 1 < argc) snprintf(A.run, sizeof A.run, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) A.iters = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) A.depth = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--inline") && i + 1 < argc) A.inline_cap = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--lat-sizes") && i + 1 < argc) snprintf(A.lat_sizes, sizeof A.lat_sizes, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--bw-sizes") && i + 1 < argc) snprintf(A.bw_sizes, sizeof A.bw_sizes, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) snprintf(A.out, sizeof A.out, "%s", argv[++i]);
        else {
            fprintf(stderr, "unknown arg %s\n", argv[i]);
            return 1;
        }
    }

    if (A.cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(A.cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set))
            fprintf(stderr, "warning: pin to cpu %d failed\n", A.cpu);
    }

    verbs_init(A.dev, A.gid_index);

    if (!strcmp(A.role, "server"))
        return run_server(&A);
    if (!A.peer[0]) { fprintf(stderr, "client needs --peer\n"); return 1; }
    return run_client(&A);
}
