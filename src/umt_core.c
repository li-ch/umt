/*
 * umt_core.c — umt core transport (rc-qp verbs over RoCE v2 link-local).
 *
 * Structure mirrors the S1 physics bench (bench/rw_pingpong.c), which is
 * proven on this fleet: raw ibverbs, no rdma_cm — QP info exchanged over a
 * TCP rendezvous side channel; AH built from the peer's fe80 GID. One
 * process-wide PD + device context; per-endpoint QP/CQ pairs so multiple
 * NCCL comms stay in isolated completion domains.
 *
 * umt core transport: 64 KB scatter-gather chunking,
 * registered-memory regions with lifetime tracking, busy-poll completions
 * with a yield budget. CPU bounce accepted in v1 (GDR out of scope).
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <net/if.h>
#include <poll.h>

#include <infiniband/verbs.h>

#include "umt.h"

#define UMT_QP_DEPTH 512
#define UMT_BOUNCE_BYTES (4 * 1024 * 1024)
/* poll-once-return: NCCL's proxy thread drives the polling cadence (it calls
 * test() in a hot loop across all outstanding slots); spinning inside test()
 * starves the other channels' progress and collapses aggregate throughput
 * (measured: 1.34 GB/s with 64 spins vs 30+ channels on 2 proxy threads) */
#define UMT_TEST_POLL_BUDGET 1

struct umt_qp_info {
    uint32_t qp_num;
    uint32_t psn;
    uint32_t rkey;
    uint32_t gid_index;
    uint64_t vaddr;
    uint8_t gid[16];
    /* frame multi-stream pool (frame mode only): the initiator's tag +
     * stream count; the acceptor announces its dedicated stream-listener
     * port (NEVER the NCCL main listener — plugin_accept and the stream
     * stepper must not race on one listen fd). Legacy deployments leave
     * all zero and no stream sockets are opened. */
    uint64_t tag;
    uint32_t nstreams;
    uint32_t stport;
};

struct umt_mr {
    struct ibv_mr *mr;
    void *base;
    size_t len;
    struct umt_mr *next;
};

struct umt_lsn {
    int lfd;
    int port;
    int pidx;       /* engine (wiring-table index) for accepted endpoints */
};

enum umt_cs { UMT_CS_TCP = 0, UMT_CS_EXCH = 1, UMT_CS_READY = 2, UMT_CS_DEAD = 3 };

/* Per-port context (C1): everything a QP needs to bind one physical port.
 * Ports on the same device share ctx/pd; separate HCAs get their own
 * (opened lazily by name). The degenerate fleet (single DAC) is one entry;
 * ZCube wiring extends the table via UMT_PORTS (see umt_init). MRs today
 * register on port 0's pd — per-port PDs are C3, gated on the cage-
 * hypothesis verdict (2 cages x 2 PFs). */
#define UMT_PORTS_MAX 8

struct umt_port {
    struct ibv_context *ctx;
    struct ibv_pd *pd;          /* shared across ports of the same device */
    int port_num;               /* 1-based verbs port on the device */
    int gid_index;
    uint8_t gid[16];
    struct ibv_port_attr pattr;
    char devname[64];
    char ifname[IFNAMSIZ];      /* netdev for ndp_prime scope */
    char pcipath[288];          /* sysfs device path (NCCL topo identity) */
};

/* frame protocol ingress event: inline payload lives in ring slot k at
 * [off, off+len); tcp event carries remaining bytes to read off the
 * socket (single stream) or assemble from the stream pool (striped).
 * Events are consumed strictly FIFO = send order. */
struct umt_fevent {
    int is_tcp;
    int striped;                    /* TCPM: assemble from the stream pool */
    int slot;                       /* ring slot (inline) */
    size_t off, len;                /* inline window */
    size_t tcp_left;                /* tcp bytes still to read */
    int base_buf;                   /* striped: recv buffer at message start */
    size_t base_off;                /* striped: offset in that buffer */
    struct umt_fevent *next;
};

#define UMT_MAX_STREAMS 16
#define UMT_STREAM_BLK_DEF (256u << 10)   /* default block per stream record */
#define UMT_STAGE_BLKS 4                  /* staged blocks per stream cap */

/* receiver-pump staged block: one wire record waiting for the proxy's
 * event-driven placement into posted NCCL buffers */
struct umt_sblk {
    size_t off, len, pos;
    struct umt_sblk *next;
};

/* acceptor-side stream connection with its 16-byte tag not yet read */
struct umt_spend {
    int fd;
    uint8_t buf[16];
    int n;
};

struct umt_ep {
    int sock;
    enum umt_cs state;
    int connect_pending;
    struct umt_port *port;      /* QP binding; defaults to ports[0] */
    /* handshake partial-progress cursors */
    int sent_n, recv_n;
    struct umt_qp_info mine, peer;
    struct ibv_qp *qp;
    struct ibv_cq *scq, *rcq;
    struct umt_mr *bounce;
    /* one-sided op tracking */
    int rdma_posted;
    int err;
    struct umt_req *tcp_sqh, *tcp_sqt;   /* hybrid TCP send FIFO */
    struct umt_req *tcp_rqh, *tcp_rqt;   /* hybrid TCP recv FIFO */
    pthread_mutex_t tcp_lock;
    int tcp_cfg;
    /* frame protocol: ring + events + send arena + framed recv FIFO */
    void *rring;                    /* recv ring: rslot_n slots */
    struct umt_mr *rring_mr;
    size_t rslot_sz;                /* 16 + fthresh */
    int rslot_n;                    /* ring slots */
    int *slot_busy;                 /* inline data pending consumption */
    size_t fthresh;                 /* inline payload boundary */
    struct umt_fevent *fevh, *fevt; /* ordered ingress events */
    void *sarena;                   /* send arena (same slot size) */
    struct umt_mr *sarena_mr;
    int *sfree;                     /* free send slots (stack), -1 end */
    int sfree_n;
    struct umt_req *frqh, *frqt;    /* framed recv FIFO */
    /* multi-stream TCP pool (frame mode, striped large sends): the
     * initiator connects nstreams sockets to the acceptor's DEDICATED
     * stream listener and tags each with {tag, id}; payload then flows
     * as self-describing block records {u64 msg_off; u64 len} so out-of-
     * order arrival places bytes at the right offsets. One pool per ep. */
    struct umt_lsn *slsn;           /* acceptor: dedicated stream listener */
    char peer_ip[48];               /* initiator: peer address for streams */
    int peer_stport;                /* initiator: peer's stream-listener port */
    int is_init;
    uint64_t tag;
    int nstreams;                   /* negotiated pool size (initiator's) */
    size_t sblk;                    /* block size per stream record */
    int sfd[UMT_MAX_STREAMS];       /* stream fds, -1 unused */
    int sconn[UMT_MAX_STREAMS];     /* 0 connecting/tagging, 1 ready */
    int sinit_done;                 /* initiator: sockets all opened */
    int sacc_done;                  /* acceptor: all streams attached */
    struct umt_spend *spend;        /* acceptor: tag reads in flight */
    int spend_n, spend_cap;
    int stagn[UMT_MAX_STREAMS];     /* initiator: tag bytes sent per stream */
    size_t s_rv[UMT_MAX_STREAMS];   /* receiver: bytes read for the head TCPM event */
    /* per-stream ingress readers (receiver side; pump-thread owned) */
    uint8_t rhdr[UMT_MAX_STREAMS][16];
    int rhdr_n[UMT_MAX_STREAMS];
    size_t r_off[UMT_MAX_STREAMS], r_left[UMT_MAX_STREAMS];
    /* socket offload: striped send syscalls (initiator) and stream reads
     * (acceptor) run on a per-ep worker so the NCCL proxy thread is not
     * the single-core TCP ceiling. Staging bounds pump read-ahead. */
    pthread_t sthr;
    int sthr_live;                  /* worker spawned */
    int sthr_stop;
    pthread_mutex_t smu;
    pthread_cond_t scv;
    umt_req_t *sqh2, *sqt2;         /* handoff queue to the sender worker */
    struct umt_sblk *sh[UMT_MAX_STREAMS], *stt[UMT_MAX_STREAMS];
    size_t sstaged[UMT_MAX_STREAMS]; /* staged bytes per stream (cap) */
    struct umt_ep *next;
};

typedef enum { UMT_REQ_SEND = 0, UMT_REQ_RECV = 1,
                UMT_REQ_TCP_SEND = 2, UMT_REQ_TCP_RECV = 3,
                UMT_REQ_F_SEND = 4, UMT_REQ_F_RECV = 5 } umt_req_kind;

struct umt_req {
    umt_req_kind kind;
    struct umt_ep *ep;
    int nbufs;                          /* 1 for sends; n for group recv */
    void *buf[UMT_MAX_GROUP];           /* user bases */
    size_t len[UMT_MAX_GROUP];
    size_t done_bytes[UMT_MAX_GROUP];   /* recv: bytes landed per buf */
    uint32_t lkey[UMT_MAX_GROUP];       /* 0 => bounce path */
    size_t chunk;                       /* chunk size (<= UMT_CHUNK) */
    size_t nchunks;                     /* total WRs for this request */
    size_t posted, completed;           /* WR cursor */
    int failed;
    struct umt_req *next;
    /* hybrid TCP path (large-message routing): per-ep FIFO ordering */
    int fd;
    int cur_buf;                    /* group cursor for TCP recv */
    size_t cur_off;
    int tcp_done;                   /* completed, awaiting its own test() */
    /* frame protocol (hybrid): send side */
    int rdma_done;                  /* notice/inline WR completed */
    /* striped multi-stream send state (fd == -2): per-stream cursor into
     * the message; header/payload phase for the record in flight */
    size_t s_off[UMT_MAX_STREAMS];  /* next block offset this stream owns */
    int s_hn[UMT_MAX_STREAMS];      /* header bytes sent (0..15) */
    size_t s_rl[UMT_MAX_STREAMS];   /* current record payload bytes left */
    size_t s_sent[UMT_MAX_STREAMS]; /* payload bytes of current record sent */
    volatile int s_tdone;           /* striped: worker finished this send */
    size_t st_db;                   /* stall watchdog: last seen done_bytes */
    int st_n;                       /* stall watchdog: no-progress test count */
    struct umt_req *fifo_next;
};

/* ------------------------------------------------------------ globals */

static struct {
    int inited;
    int debug;
    pthread_mutex_t lock;
    struct ibv_device **devs;
    int nports;
    struct umt_port ports[UMT_PORTS_MAX];
    struct umt_mr *mrs;
    struct umt_ep *eps;
    void (*logfn)(const char *fmt, ...);
} G = { .lock = PTHREAD_MUTEX_INITIALIZER };

#define DBG(fmt, ...) do { if (G.debug) \
    fprintf(stderr, "umt[dbg] " fmt "\n", ##__VA_ARGS__); } while (0)

#define LOG(...) do { if (G.logfn) G.logfn(__VA_ARGS__); } while (0)
#define UMT_LOG_STDERR(...) do { fprintf(stderr, __VA_ARGS__); } while (0)

const char *umt_errstr(int rc)
{
    switch (rc) {
    case 0: return "ok";
    case -1: return "verbs/transport error";
    case -2: return "not initialized";
    case -3: return "endpoint not ready";
    case -4: return "unsupported operation for this buffer";
    case -5: return "out of memory";
    default: return "unknown";
    }
}

void umt_log_set(void (*fn)(const char *fmt, ...)) { G.logfn = fn; }

/* ------------------------------------------------------------- helpers */

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static void set_nonblock(int fd, int on)
{
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0) return;
    fcntl(fd, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
}

static int tcp_listen_any(int *out_port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = htons((uint16_t)*out_port);   /* 0 = ephemeral */
    if (bind(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }
    if (listen(fd, 16)) { close(fd); return -1; }
    socklen_t al = sizeof a;
    getsockname(fd, (struct sockaddr *)&a, &al);
    *out_port = ntohs(a.sin_port);
    return fd;
}

/* ---------------------------------------------------------------- init */

/* open (or reuse) a device context + pd by device name; ports of the same
 * device share one ctx/pd pair */
static struct ibv_context *port_ctx_get(const char *devname, struct ibv_pd **pd_out)
{
    for (int i = 0; i < G.nports; i++)
        if (!strcmp(G.ports[i].devname, devname)) {
            *pd_out = G.ports[i].pd;
            return G.ports[i].ctx;
        }
    struct ibv_device *d = NULL;
    for (int i = 0; G.devs[i]; i++)
        if (!strcmp(ibv_get_device_name(G.devs[i]), devname)) d = G.devs[i];
    if (!d) { UMT_LOG_STDERR("umt: device %s not found\n", devname); return NULL; }
    struct ibv_context *ctx = ibv_open_device(d);
    if (!ctx) return NULL;
    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    if (!pd) { ibv_close_device(ctx); return NULL; }
    *pd_out = pd;
    return ctx;
}

/* fill one port entry: device/port/gid (gid_index < 0 -> auto link-local
 * scan on that port) + the netdev ndp_prime will scope to */
static int port_fill(struct umt_port *p, const char *devname, int port_num,
                     int gid_index, const char *ifname)
{
    snprintf(p->devname, sizeof p->devname, "%s", devname);
    p->port_num = port_num;
    p->ctx = port_ctx_get(devname, &p->pd);
    if (!p->ctx) return -1;
    if (ibv_query_port(p->ctx, port_num, &p->pattr)) return -1;

    int idx = -1;
    union ibv_gid g, best;
    memset(&best, 0, sizeof best);
    for (int i = 0; i < p->pattr.gid_tbl_len; i++) {
        if (ibv_query_gid(p->ctx, port_num, i, &g)) continue;
        if (g.raw[0] == 0xfe && g.raw[1] == 0x80) { idx = i; best = g; }
    }
    if (gid_index >= 0) {
        idx = gid_index;
        if (ibv_query_gid(p->ctx, port_num, idx, &best)) return -1;
    }
    if (idx < 0) {
        UMT_LOG_STDERR("umt: no link-local gid on %s port %d\n", devname, port_num);
        return -1;
    }
    p->gid_index = idx;
    memcpy(p->gid, best.raw, 16);
    const char *def = getenv("UMT_IFACE");
    snprintf(p->ifname, sizeof p->ifname, "%s",
             (ifname && ifname[0]) ? ifname : (def ? def : "enp1s0f0np0"));
    /* PCI identity for the NCCL topology: distinct engines must map to
     * distinct topo nodes or NCCL collapses them onto one device */
    char sysp[128];
    snprintf(sysp, sizeof sysp, "/sys/class/infiniband/%s/device", devname);
    char *rp = realpath(sysp, NULL);   /* PATH_MAX-sized, library-allocated */
    if (rp) {
        size_t n = strlen(rp);
        if (n > 0) rp[n - 1] = '0';   /* merge multi-function ports (as NCCL IB) */
        snprintf(p->pcipath, sizeof p->pcipath, "%s", rp);
        free(rp);
    } else {
        p->pcipath[0] = 0;
    }
    return 0;
}

int umt_init(const char *dev, int gid_index)
{
    pthread_mutex_lock(&G.lock);
    if (G.inited) { pthread_mutex_unlock(&G.lock); return 0; }

    G.debug = getenv("UMT_DEBUG") != NULL;
    int n = 0;
    G.devs = ibv_get_device_list(&n);
    if (!G.devs || n == 0) { pthread_mutex_unlock(&G.lock); return -1; }

    /* wiring table (C1): UMT_PORTS="dev:port:gid:iface;..." — one entry per
     * physical port, semicolon-separated; ports of one device share ctx/pd.
     * Unset -> legacy single-port behavior exactly (dev arg, verbs port 1,
     * UMT_IFACE netdev). gid -1 = auto link-local on that port. */
    const char *spec = getenv("UMT_PORTS");
    if (spec && spec[0]) {
        char buf[512];
        snprintf(buf, sizeof buf, "%s", spec);
        char *save = NULL;
        for (char *tok = strtok_r(buf, ";", &save);
             tok && G.nports < UMT_PORTS_MAX; tok = strtok_r(NULL, ";", &save)) {
            char devname[64] = "", ifname[IFNAMSIZ] = "";
            int pn = 1, gi = -1;
            if (sscanf(tok, "%63[^:]:%d:%d:%15s", devname, &pn, &gi, ifname) < 2) {
                UMT_LOG_STDERR("umt: bad UMT_PORTS entry '%s' (want dev:port:gid:iface)\n", tok);
                continue;
            }
            if (port_fill(&G.ports[G.nports], devname, pn, gi, ifname)) {
                pthread_mutex_unlock(&G.lock);
                return -1;
            }
            G.nports++;
        }
        if (G.nports < 1) { pthread_mutex_unlock(&G.lock); return -1; }
    } else {
        const char *devname = dev ? dev : "rocep1s0f0";
        if (port_fill(&G.ports[0], devname, 1, gid_index, NULL)) {
            pthread_mutex_unlock(&G.lock);
            return -1;
        }
        G.nports = 1;
    }

    G.inited = 1;
    pthread_mutex_unlock(&G.lock);
    return 0;
}

/* ------------------------------------------------------- qp machinery */

/* create QP + walk to INIT (no peer info needed) */
static int qp_create_init(struct umt_ep *ep)
{
    static int qp_wr = -1, cq_sz = -1;
    if (qp_wr < 0) {
        const char *e = getenv("UMT_QP_MAX_WR");
        qp_wr = e ? atoi(e) : UMT_QP_DEPTH;
    }
    if (cq_sz < 0) {
        const char *e = getenv("UMT_CQ_SIZE");
        cq_sz = e ? atoi(e) : UMT_QP_DEPTH * 2;
    }
    struct ibv_qp_init_attr ia;
    memset(&ia, 0, sizeof ia);
    ia.send_cq = ep->scq;
    ia.recv_cq = ep->rcq;
    ia.qp_type = IBV_QPT_RC;
    ia.cap.max_send_wr = (uint32_t)qp_wr;
    ia.cap.max_recv_wr = (uint32_t)qp_wr;
    ia.cap.max_send_sge = 4;
    ia.cap.max_recv_sge = 4;
    ia.cap.max_inline_data = UMT_INLINE_MAX;
    ep->qp = ibv_create_qp(ep->port->pd, &ia);
    if (!ep->qp) return -1;

    struct ibv_qp_attr a;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_INIT;
    a.pkey_index = 0;
    a.port_num = (uint8_t)ep->port->port_num;
    a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                        IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(ep->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
                                  IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        return -1;
    ep->mine.qp_num = ep->qp->qp_num;
    return 0;
}

/* walk to RTR/RTS using peer info from the handshake exchange */
static int qp_connect(struct umt_ep *ep)
{
    struct ibv_qp_attr a;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = ep->port->pattr.active_mtu;   /* follows the link MTU */
    a.dest_qp_num = ep->peer.qp_num;
    a.rq_psn = ep->peer.psn;
    a.max_dest_rd_atomic = 16;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    memcpy(a.ah_attr.grh.dgid.raw, ep->peer.gid, 16);
    a.ah_attr.grh.sgid_index = (uint8_t)ep->port->gid_index;
    a.ah_attr.grh.hop_limit = 1;
    a.ah_attr.port_num = (uint8_t)ep->port->port_num;
    if (ibv_modify_qp(ep->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                  IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                  IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        return -1;

    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 14;
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.sq_psn = ep->mine.psn;
    a.max_rd_atomic = 16;
    if (ibv_modify_qp(ep->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT |
                                  IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                  IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC))
        return -1;
    return 0;
}

static struct umt_ep *ep_new(int sock, int pidx)
{
    struct umt_ep *ep = calloc(1, sizeof *ep);
    if (!ep) return NULL;
    ep->sock = sock;
    ep->state = UMT_CS_EXCH;
    if (pidx < 0) pidx = 0;
    if (pidx >= G.nports) pidx = 0;
    ep->port = &G.ports[pidx];
    pthread_mutex_init(&ep->tcp_lock, NULL);          /* default binding; C2 adds role-based */
    ep->next = G.eps;
    G.eps = ep;
    return ep;
}

/* Prime the kernel IPv6 neighbor entry for a peer GID: one UDP byte to the
 * link-local address forces NDP resolution, which mlx5 RoCEv2 needs when it
 * builds the GID-based AH at RTR time. Entries are GC'd after ~60-90 s idle
 * on this fleet, after which QPs silently blackhole — so prime per
 * connection, right before qp_connect (found in S2 debugging; the S1 bench
 * survived only because every matrix was preceded by a script-level ping). */
static void ndp_prime(const struct umt_port *port, const uint8_t gid[16])
{
    struct sockaddr_in6 sa;
    memset(&sa, 0, sizeof sa);
    sa.sin6_family = AF_INET6;
    memcpy(&sa.sin6_addr, gid, 16);
    sa.sin6_scope_id = if_nametoindex(port->ifname[0] ? port->ifname : "enp1s0f0np0");
    int fd = socket(AF_INET6, SOCK_DGRAM, 0);
    if (fd < 0) return;
    uint8_t byte = 1;
    sendto(fd, &byte, 1, 0, (struct sockaddr *)&sa, sizeof sa);  /* drop ok */
    close(fd);
}

/* ------------------------------------------------------- listen/accept */

umt_lsn_t *umt_listen_p(int port, int pidx)
{
    if (!G.inited) return NULL;
    umt_lsn_t *l = calloc(1, sizeof *l);
    if (!l) return NULL;
    l->pidx = pidx;
    int p = port;                               /* bind requested port */
    int fd = tcp_listen_any(&p);
    if (fd < 0) { free(l); return NULL; }
    /* nonblocking accept: poll-driven callers (the SGLang backend's
     * receiver poll) must not freeze the scheduler event loop waiting
     * for a peer that is itself gated on our progress */
    set_nonblock(fd, 1);
    l->lfd = fd;
    l->port = p;
    return l;
}

umt_lsn_t *umt_listen(int port)
{
    return umt_listen_p(port, 0);
}

int umt_port_count(void)
{
    return G.inited ? G.nports : 1;
}

const char *umt_port_pcipath(int pidx)
{
    if (!G.inited || pidx < 0 || pidx >= G.nports) return NULL;
    return G.ports[pidx].pcipath[0] ? G.ports[pidx].pcipath : NULL;
}

int umt_listen_port(const umt_lsn_t *l) { return l ? l->port : -1; }

umt_ep_t *umt_accept(umt_lsn_t *l)
{
    struct sockaddr_in ca;
    socklen_t cl = sizeof ca;
    int fd = accept(l->lfd, (struct sockaddr *)&ca, &cl);
    if (fd < 0) return NULL;
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    set_nonblock(fd, 1);
    struct umt_ep *ep = ep_new(fd, l->pidx);
    if (ep) ep->is_init = 0;
    return ep;
}

/* ------------------------------------------------------------- connect */

umt_ep_t *umt_connect_p(const char *ip, int port, int pidx)
{
    if (!G.inited) return NULL;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    inet_pton(AF_INET, ip, &a.sin_addr);
    a.sin_port = htons((uint16_t)port);
    set_nonblock(fd, 1);
    int rc = connect(fd, (struct sockaddr *)&a, sizeof a);
    struct umt_ep *ep = calloc(1, sizeof *ep);
    if (!ep) { close(fd); return NULL; }
    ep->sock = fd;
    if (pidx < 0) pidx = 0;
    if (pidx >= G.nports) pidx = 0;
    ep->port = &G.ports[pidx];
    /* remember the peer address: the frame stream pool reconnects here
     * (port comes later from the handshake's dedicated stream listener) */
    snprintf(ep->peer_ip, sizeof ep->peer_ip, "%s", ip);
    ep->is_init = 1;
    pthread_mutex_init(&ep->tcp_lock, NULL);          /* default binding; C2 adds role-based */
    ep->state = UMT_CS_TCP;
    if (rc == 0) ep->state = UMT_CS_EXCH;      /* immediate (localhost-ish) */
    else if (errno == EINPROGRESS) ep->connect_pending = 1;
    else { close(fd); free(ep); return NULL; }
    ep->next = G.eps;
    G.eps = ep;
    return ep;
}

umt_ep_t *umt_connect(const char *ip, int port)
{
    return umt_connect_p(ip, port, 0);
}

int umt_ep_ready(const umt_ep_t *ep) { return ep && ep->state == UMT_CS_READY; }

static int frame_setup(struct umt_ep *ep);

/* advance the connection state machine; 0 ok (maybe not ready yet) */
int umt_ep_progress(umt_ep_t *ep)
{
    if (!ep) return -1;
    if (ep->state == UMT_CS_READY) return 0;
    if (ep->state == UMT_CS_DEAD) return -1;

    if (ep->state == UMT_CS_TCP) {
        struct pollfd p = { .fd = ep->sock, .events = POLLOUT };
        if (poll(&p, 1, 0) != 1) return 0;
        int err = 0;
        socklen_t el = sizeof err;
        getsockopt(ep->sock, SOL_SOCKET, SO_ERROR, &err, &el);
        if (err) { DBG("tcp connect failed err=%d", err); ep->state = UMT_CS_DEAD; return -1; }
        DBG("tcp connected -> EXCH");
        ep->state = UMT_CS_EXCH;
    }

    if (ep->state == UMT_CS_EXCH) {
        /* resources + QP-to-INIT lazily once (qp_num needed for the exchange) */
        if (ep->qp == NULL) {
            ep->scq = ibv_create_cq(ep->port->ctx, UMT_QP_DEPTH * 2, NULL, NULL, 0);
            ep->rcq = ibv_create_cq(ep->port->ctx, UMT_QP_DEPTH * 2, NULL, NULL, 0);
            if (!ep->scq || !ep->rcq) { ep->state = UMT_CS_DEAD; return -1; }
            if (qp_create_init(ep)) { ep->state = UMT_CS_DEAD; return -1; }
            ep->mine.psn = (uint32_t)(now_ns() & 0xffffff);
            ep->mine.gid_index = (uint32_t)ep->port->gid_index;
            memcpy(ep->mine.gid, ep->port->gid, 16);
            if (getenv("UMT_FRAME")) {
                if (ep->is_init) {
                    const char *se = getenv("UMT_STREAMS");
                    int want = se ? atoi(se) : 4;
                    if (want < 0) want = 0;
                    if (want > UMT_MAX_STREAMS) want = UMT_MAX_STREAMS;
                    ep->mine.nstreams = (uint32_t)want;
                    ep->mine.tag = now_ns() ^ ((uint64_t)(uintptr_t)ep << 20);
                } else if (ep->slsn == NULL) {
                    /* dedicated stream listener: plugin_accept must never
                     * race the stream stepper on the NCCL main listener */
                    ep->slsn = umt_listen(0);
                    if (ep->slsn)
                        ep->mine.stport = (uint32_t)umt_listen_port(ep->slsn);
                }
            }
            /* mine.rkey/vaddr carry the exported region (kv path) or 0 */
        }
        /* exchange (nonblocking, partial-safe) */
        uint8_t *out = (uint8_t *)&ep->mine;
        while (ep->sent_n < (int)sizeof ep->mine) {
            ssize_t w = send(ep->sock, out + ep->sent_n, sizeof ep->mine - ep->sent_n, MSG_NOSIGNAL);
            if (w > 0) { ep->sent_n += (int)w; continue; }
            if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
            ep->state = UMT_CS_DEAD;
            return -1;
        }
        uint8_t *in = (uint8_t *)&ep->peer;
        while (ep->recv_n < (int)sizeof ep->peer) {
            ssize_t r = recv(ep->sock, in + ep->recv_n, sizeof ep->peer - ep->recv_n, 0);
            if (r > 0) { ep->recv_n += (int)r; continue; }
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
            ep->state = UMT_CS_DEAD;
            return -1;
        }
        if (ep->sent_n == (int)sizeof ep->mine && ep->recv_n == (int)sizeof ep->peer) {
            DBG("exch complete: peer qp=%u psn=%u -> RTR/RTS",
                ep->peer.qp_num, ep->peer.psn);
            ndp_prime(ep->port, ep->peer.gid);
            if (qp_connect(ep)) {
                DBG("qp_connect failed errno=%d", errno);
                ep->state = UMT_CS_DEAD;
                return -1;
            }
            ep->state = UMT_CS_READY;
            DBG("ep READY");
            set_nonblock(ep->sock, 1);  /* hybrid data channel: nonblocking */
            if (!ep->tcp_cfg) {
                int bufsz = 4 << 20, one = 1;
                setsockopt(ep->sock, SOL_SOCKET, SO_SNDBUF, &bufsz, sizeof bufsz);
                setsockopt(ep->sock, SOL_SOCKET, SO_RCVBUF, &bufsz, sizeof bufsz);
                setsockopt(ep->sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                ep->tcp_cfg = 1;
            }
            if (getenv("UMT_FRAME"))
                frame_setup(ep);   /* post the ring NOW: a lazy setup waits
                                    * for the peer's first irecv, which NCCL's
                                    * recvProxy may defer, RNR-blocking the
                                    * sender's very first send forever */
        }
    }
    return 0;
}

void umt_ep_close(umt_ep_t *ep)
{
    if (!ep) return;
    if (ep->qp) ibv_destroy_qp(ep->qp);
    if (ep->scq) ibv_destroy_cq(ep->scq);
    if (ep->rcq) ibv_destroy_cq(ep->rcq);
    close(ep->sock);
    for (int i = 0; i < UMT_MAX_STREAMS; i++)
        if (ep->sfd[i] >= 0) close(ep->sfd[i]);
    for (int i = 0; i < ep->spend_n; i++) close(ep->spend[i].fd);
    free(ep->spend);
    if (ep->slsn) umt_listen_close(ep->slsn);
    if (ep->sthr_live) {
        pthread_mutex_lock(&ep->smu);
        ep->sthr_stop = 1;
        pthread_cond_broadcast(&ep->scv);
        pthread_mutex_unlock(&ep->smu);
        pthread_join(ep->sthr, NULL);
    }
    for (int i = 0; i < UMT_MAX_STREAMS; i++) {
        struct umt_sblk *b = ep->sh[i];
        while (b) {
            struct umt_sblk *nb = b->next;
            free(b);
            b = nb;
        }
    }
    free(ep);
}

void umt_listen_close(umt_lsn_t *l)
{
    if (!l) return;
    close(l->lfd);
    free(l);
}

/* ------------------------------------------------------------ mr logic */

umt_mr_t *umt_reg_mr_on(int pidx, void *buf, size_t len)
{
    if (!G.inited) return NULL;
    if (pidx < 0 || pidx >= G.nports) pidx = 0;
    umt_mr_t *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                 IBV_ACCESS_REMOTE_READ;
    /* the engine's own pd: engines are separate devices with separate
     * protection domains, and an MR posted to a QP of engine X must be
     * registered there */
    m->mr = ibv_reg_mr(G.ports[pidx].pd, buf, len, access);
    if (!m->mr) { free(m); return NULL; }
    m->base = buf;
    m->len = len;
    pthread_mutex_lock(&G.lock);
    m->next = G.mrs;
    G.mrs = m;
    pthread_mutex_unlock(&G.lock);
    return m;
}

umt_mr_t *umt_reg_mr(void *buf, size_t len)
{
    return umt_reg_mr_on(0, buf, len);
}

umt_mr_t *umt_reg_mr_ep(umt_ep_t *ep, void *buf, size_t len)
{
    if (!ep) return umt_reg_mr(buf, len);
    for (int i = 0; i < G.nports; i++)
        if (&G.ports[i] == ep->port) return umt_reg_mr_on(i, buf, len);
    return umt_reg_mr(buf, len);
}

void umt_dereg_mr(umt_mr_t *m)
{
    if (!m) return;
    pthread_mutex_lock(&G.lock);
    for (umt_mr_t **pp = &G.mrs; *pp; pp = &(*pp)->next) {
        if (*pp == m) { *pp = m->next; break; }
    }
    pthread_mutex_unlock(&G.lock);
    ibv_dereg_mr(m->mr);
    free(m);
}

uint32_t umt_mr_lkey(const umt_mr_t *m) { return m ? m->mr->lkey : 0; }
uint32_t umt_mr_rkey(const umt_mr_t *m) { return m ? m->mr->rkey : 0; }

/* ---------------------------------------------------------- data path */

static void req_free(umt_req_t *r) { free(r); }

/* post up to budget send WRs for a request starting at r->posted.
 * returns chunks posted, -1 fatal, -2 transient (queue full: retry later) */
static int post_send_chunks(umt_req_t *r, int budget)
{
    struct umt_ep *ep = r->ep;
    void *base = r->buf[0];
    int posted_now = 0;
    while (r->posted < r->nchunks && posted_now < budget) {
        size_t off = (size_t)r->posted * r->chunk;   /* resume from cursor */
        size_t clen = r->len[0] - off;
        if (clen > r->chunk) clen = r->chunk;
        struct ibv_sge sg;
        memset(&sg, 0, sizeof sg);
        sg.addr = (uint64_t)(uintptr_t)base + off;
        sg.length = (uint32_t)clen;
        sg.lkey = r->lkey[0];
        struct ibv_send_wr w;
        struct ibv_send_wr *bad = NULL;
        memset(&w, 0, sizeof w);
        w.wr_id = (uintptr_t)r;
        w.opcode = IBV_WR_SEND;
        w.sg_list = &sg;
        w.num_sge = 1;
        w.send_flags = IBV_SEND_SIGNALED |
                       ((clen <= UMT_INLINE_MAX) ? IBV_SEND_INLINE : 0);
        if (ibv_post_send(ep->qp, &w, &bad)) {
            if (errno == ENOMEM || errno == ENOBUFS)
                return posted_now > 0 ? posted_now : -2;   /* SQ full: retry */
            return -1;
        }
        r->posted++;
        posted_now++;
    }
    return posted_now;
}

umt_req_t *umt_isend(umt_ep_t *ep, void *buf, size_t len, uint32_t lkey)
{
    if (!ep || ep->state != UMT_CS_READY) return NULL;
    umt_req_t *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->kind = UMT_REQ_SEND;
    r->ep = ep;
    r->buf[0] = buf;
    r->len[0] = len;
    r->lkey[0] = lkey;
    r->chunk = UMT_CHUNK;
    /* len==0 (NCCL connection-sync sends): one 0-byte WR keeps the wire
     * protocol symmetric with the peer's matching 0-byte recv */
    r->nchunks = len ? (len + UMT_CHUNK - 1) / UMT_CHUNK : 1;
    if (post_send_chunks(r, UMT_SQ_BUDGET) == -1) { free(r); return NULL; }
    return r;   /* -2 (SQ temporarily full): umt_test refills later */
}

/* chunks for one buffer (0-length = 1 zero-byte chunk, symmetric with send) */
static size_t buf_nchunks(size_t len, size_t chunk)
{
    return len ? (len + chunk - 1) / chunk : 1;
}

/* post up to budget recv WRs for a grouped request at r->posted.
 * returns chunks posted, -1 fatal, -2 transient (queue full: retry later) */
static int post_recv_chunks(umt_req_t *r, int budget)
{
    struct umt_ep *ep = r->ep;
    int posted_now = 0;
    while (r->posted < r->nchunks && posted_now < budget) {
        /* map global chunk index -> (buf i, offset) */
        size_t acc = 0;
        int i = 0;
        size_t off = 0;
        for (i = 0; i < r->nbufs; i++) {
            size_t nch = buf_nchunks(r->len[i], r->chunk);
            if (r->posted < acc + nch) { off = (r->posted - acc) * r->chunk; break; }
            acc += nch;
        }
        if (i == r->nbufs) return -1;               /* cursor corruption */
        size_t clen = r->len[i] - off;
        if (clen > r->chunk) clen = r->chunk;
        struct ibv_sge sg;
        memset(&sg, 0, sizeof sg);
        sg.addr = (uint64_t)(uintptr_t)r->buf[i] + off;
        sg.length = (uint32_t)clen;
        sg.lkey = r->lkey[i];
        struct ibv_recv_wr w;
        struct ibv_recv_wr *bad = NULL;
        memset(&w, 0, sizeof w);
        w.wr_id = (uintptr_t)r;
        w.sg_list = &sg;
        w.num_sge = 1;
        if (ibv_post_recv(ep->qp, &w, &bad)) {
            if (errno == ENOMEM || errno == ENOBUFS)
                return posted_now > 0 ? posted_now : -2;   /* RQ full: retry */
            return -1;
        }
        r->posted++;
        posted_now++;
    }
    return posted_now;
}

umt_req_t *umt_irecv_group(umt_ep_t *ep, int n, void **bufs, size_t *lens, uint32_t *lkeys)
{
    if (!ep || ep->state != UMT_CS_READY || n < 1 || n > UMT_MAX_GROUP) return NULL;
    umt_req_t *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->kind = UMT_REQ_RECV;
    r->ep = ep;
    r->nbufs = n;
    r->chunk = UMT_CHUNK;
    size_t total = 0;
    for (int i = 0; i < n; i++) {
        r->buf[i] = bufs[i];
        r->len[i] = lens[i];
        r->lkey[i] = lkeys[i];
        total += buf_nchunks(lens[i], UMT_CHUNK);
    }
    r->nchunks = total;
    if (post_recv_chunks(r, UMT_SQ_BUDGET) == -1) { free(r); return NULL; }
    return r;   /* -2 (RQ temporarily full): umt_test refills later */
}

umt_req_t *umt_irecv(umt_ep_t *ep, void *buf, size_t len, uint32_t lkey)
{
    size_t lens[1] = { len };
    uint32_t lkeys[1] = { lkey };
    return umt_irecv_group(ep, 1, (void *[]){ buf }, lens, lkeys);
}

/* reap completions on an ep's CQs (both, independent budgets) */
static int ep_poll(umt_ep_t *ep, int budget)
{
    struct ibv_wc wc;
    int n;
    int left = budget;
    while (left-- > 0 && (n = ibv_poll_cq(ep->scq, 1, &wc)) > 0) {
        if (wc.wr_id == 0) {                    /* one-sided completion */
            if (wc.status != IBV_WC_SUCCESS) {
                fprintf(stderr, "umt: WC err (one-sided) status=%d (%s)\n",
                        wc.status, ibv_wc_status_str(wc.status));
                ep->err = 1; return -1;
            }
            ep->rdma_posted--;
            continue;
        }
        umt_req_t *r = (umt_req_t *)(uintptr_t)wc.wr_id;
        if (wc.status != IBV_WC_SUCCESS) {
            fprintf(stderr, "umt: WC err (send) status=%d (%s) opcode=%d len=%u\n",
                    wc.status, ibv_wc_status_str(wc.status), wc.opcode, wc.byte_len);
            r->failed = 1; ep->err = 1; return -1;
        }
        r->completed++;
    }
    left = budget;
    while (left-- > 0 && (n = ibv_poll_cq(ep->rcq, 1, &wc)) > 0) {
        umt_req_t *r = (umt_req_t *)(uintptr_t)wc.wr_id;
        if (wc.status != IBV_WC_SUCCESS) {
            fprintf(stderr, "umt: WC err (recv) status=%d (%s) opcode=%d len=%u\n",
                    wc.status, ibv_wc_status_str(wc.status), wc.opcode, wc.byte_len);
            r->failed = 1; ep->err = 1; return -1;
        }
        r->completed++;
        if (r->kind == UMT_REQ_RECV) {
            /* attribute bytes to the right buffer by chunk cursor */
            size_t done_before = r->completed - 1;
            size_t acc = 0;
            for (int i = 0; i < r->nbufs; i++) {
                size_t nch = buf_nchunks(r->len[i], r->chunk);
                if (done_before < acc + nch) {
                    size_t chunk_i = done_before - acc;
                    size_t clen = r->len[i] - chunk_i * r->chunk;
                    if (clen > r->chunk) clen = r->chunk;
                    r->done_bytes[i] += clen;
                    break;
                }
                acc += nch;
            }
        }
    }
    return 0;
}

static int tcp_test(umt_req_t *r, int *done, size_t *sizes);
static int frame_test(umt_req_t *r, int *done, size_t *sizes);

int umt_test(umt_req_t *r, int *done, size_t *sizes)
{
    if (!r) return -1;
    *done = 0;
    if (r->kind == UMT_REQ_TCP_SEND || r->kind == UMT_REQ_TCP_RECV)
        return tcp_test(r, done, sizes);
    if (r->kind == UMT_REQ_F_SEND || r->kind == UMT_REQ_F_RECV)
        return frame_test(r, done, sizes);
    ep_poll(r->ep, 32);
    if (r->failed) { *done = 1; return -1; }
    /* refill posting cursors */
    if (r->posted < r->nchunks) {
        if (r->kind == UMT_REQ_SEND) post_send_chunks(r, UMT_SQ_BUDGET);
        else post_recv_chunks(r, UMT_SQ_BUDGET);
    }
    if (r->completed >= r->nchunks) {
        *done = 1;
        if (sizes) {
            if (r->kind == UMT_REQ_SEND) sizes[0] = r->len[0];
            else for (int i = 0; i < r->nbufs; i++) sizes[i] = r->done_bytes[i];
        }
        req_free(r);
        return 0;
    }
    return 0;
}

/* kv path: export a region so the peer can WRITE/READ it one-sided; call
 * before the handshake completes (during connect). */
int umt_ep_export(umt_ep_t *ep, umt_mr_t *m)
{
    if (!ep || !m || ep->state == UMT_CS_READY) return -1;
    ep->mine.rkey = m->mr->rkey;
    ep->mine.vaddr = (uint64_t)(uintptr_t)m->base;
    return 0;
}

/* --------------------------------------------------- one-sided ops (kv) */

int umt_rdma_write(umt_ep_t *ep, uint64_t remote_addr, uint32_t remote_rkey,
                   void *local, size_t len, uint32_t lkey, uint32_t flags)
{
    if (!ep || ep->state != UMT_CS_READY) return -3;
    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = (uint64_t)(uintptr_t)local;
    sg.length = (uint32_t)len;
    sg.lkey = lkey;
    struct ibv_send_wr w;
    struct ibv_send_wr *bad = NULL;
    memset(&w, 0, sizeof w);
    w.wr_id = 0;                     /* one-sided: no per-req tracking */
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &sg;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_SIGNALED;
    w.wr.rdma.remote_addr = remote_addr;
    w.wr.rdma.rkey = remote_rkey;
    if (ibv_post_send(ep->qp, &w, &bad)) return -1;
    ep->rdma_posted++;
    return 0;
}

int umt_rdma_read(umt_ep_t *ep, void *local, size_t len, uint32_t lkey,
                  uint64_t remote_addr, uint32_t remote_rkey, uint32_t flags)
{
    if (!ep || ep->state != UMT_CS_READY) return -3;
    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = (uint64_t)(uintptr_t)local;
    sg.length = (uint32_t)len;
    sg.lkey = lkey;
    struct ibv_send_wr w;
    struct ibv_send_wr *bad = NULL;
    memset(&w, 0, sizeof w);
    w.wr_id = 0;
    w.opcode = IBV_WR_RDMA_READ;
    w.sg_list = &sg;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_SIGNALED;
    w.wr.rdma.remote_addr = remote_addr;
    w.wr.rdma.rkey = remote_rkey;
    if (ibv_post_send(ep->qp, &w, &bad)) return -1;
    ep->rdma_posted++;
    DBG("rdma_read post: qp=%u local=%llx len=%zu ra=%llx rkey=%x posted=%d",
        ep->mine.qp_num, (unsigned long long)(uintptr_t)local, len,
        (unsigned long long)remote_addr, remote_rkey, ep->rdma_posted);
    return 0;
}

int umt_rdma_posted(umt_ep_t *ep) { return ep ? ep->rdma_posted : -1; }

int umt_rdma_poll(umt_ep_t *ep, int budget)
{
    if (!ep) return -1;
    struct ibv_wc wc;
    int reaped = 0;
    while (reaped < budget) {
        int n = ibv_poll_cq(ep->scq, 1, &wc);
        if (n == 0) break;
        if (n < 0) return -1;
        if (wc.wr_id == 0) {                 /* one-sided completion */
            if (G.debug)
                fprintf(stderr, "umt[dbg] rdma cqe: qp=%u opcode=%d byte_len=%u status=%d posted-- ->%d\n",
                        ep->mine.qp_num, wc.opcode, wc.byte_len, wc.status,
                        ep->rdma_posted - 1);
            if (wc.status != IBV_WC_SUCCESS) { ep->err = 1; return -1; }
            ep->rdma_posted--;
            reaped++;
            continue;
        }
        umt_req_t *r = (umt_req_t *)(uintptr_t)wc.wr_id;
        if (wc.status != IBV_WC_SUCCESS) { r->failed = 1; ep->err = 1; return -1; }
        r->completed++;
        reaped++;
    }
    return reaped;
}

uint32_t umt_ep_peer_rkey(const umt_ep_t *ep) { return ep ? ep->peer.rkey : 0; }
uint64_t umt_ep_peer_vaddr(const umt_ep_t *ep) { return ep ? ep->peer.vaddr : 0; }

/* -------------------------------------- hybrid TCP data path */

/* The handshake socket doubles as a full-duplex nonblocking data channel
 * for size-routed large messages (the engine wall binds RDMA at ~11.4
 * GB/s while kernel TCP scales past it with many sockets). Sends and
 * recvs each queue on a per-ep FIFO so concurrent requests on one
 * socket stay byte-stream ordered. */

static void tcp_fifo_push(struct umt_ep *ep, umt_req_t *r, int is_send)
{
    r->fifo_next = NULL;
    if (is_send) {
        if (ep->tcp_sqt) { ep->tcp_sqt->fifo_next = r; ep->tcp_sqt = r; }
        else { ep->tcp_sqh = ep->tcp_sqt = r; }
    } else {
        if (ep->tcp_rqt) { ep->tcp_rqt->fifo_next = r; ep->tcp_rqt = r; }
        else { ep->tcp_rqh = ep->tcp_rqt = r; }
    }
}

static void tcp_fifo_pop(struct umt_ep *ep, umt_req_t *r, int is_send)
{
    if (is_send) {
        ep->tcp_sqh = r->fifo_next;
        if (!ep->tcp_sqh) ep->tcp_sqt = NULL;
    } else {
        ep->tcp_rqh = r->fifo_next;
        if (!ep->tcp_rqh) ep->tcp_rqt = NULL;
    }
    r->fifo_next = NULL;
}

umt_req_t *umt_tcp_isend(umt_ep_t *ep, void *buf, size_t len)
{
    static int tr = -1;
    if (tr < 0) tr = getenv("UMT_TRACE_TCP") != NULL;
    if (!ep || ep->state != UMT_CS_READY) return NULL;
    umt_req_t *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    if (tr) fprintf(stderr, "umt[tp] isend len=%zu fd=%d\n", len, ep->sock);
    r->kind = UMT_REQ_TCP_SEND;
    r->ep = ep;
    r->fd = ep->sock;
    r->buf[0] = buf;
    r->len[0] = len;
    r->nchunks = 1;
    tcp_fifo_push(ep, r, 1);
    return r;
}

umt_req_t *umt_tcp_irecv_group(umt_ep_t *ep, int n, void **bufs, size_t *lens)
{
    static int tr2 = -1;
    if (tr2 < 0) tr2 = getenv("UMT_TRACE_TCP") != NULL;
    if (!ep || ep->state != UMT_CS_READY || n < 1 || n > UMT_MAX_GROUP)
        return NULL;
    if (tr2) {
        size_t tot = 0;
        for (int i = 0; i < n; i++) tot += lens[i];
        fprintf(stderr, "umt[tp] irecv n=%d tot=%zu fd=%d\n", n, tot, ep->sock);
    }
    umt_req_t *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->kind = UMT_REQ_TCP_RECV;
    r->ep = ep;
    r->fd = ep->sock;
    r->nbufs = n;
    r->nchunks = 0;
    for (int i = 0; i < n; i++) {
        r->buf[i] = bufs[i];
        r->len[i] = lens[i];
        r->nchunks += lens[i] ? 1 : 0;            /* 0-len buffers pass through */
    }
    tcp_fifo_push(ep, r, 0);
    return r;
}

/* advance the FIFO-head send; 0 pending, 1 done, -1 error */
static int tcp_progress_send(umt_req_t *r)
{
    while (r->done_bytes[0] < r->len[0]) {
        ssize_t w = send(r->fd, (uint8_t *)r->buf[0] + r->done_bytes[0],
                         r->len[0] - r->done_bytes[0], MSG_DONTWAIT);
        if (w > 0) { r->done_bytes[0] += (size_t)w; continue; }
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
        return -1;
    }
    return 1;
}

/* advance the FIFO-head recv across its group buffers; same returns */
static int tcp_progress_recv(umt_req_t *r)
{
    while (r->cur_buf < r->nbufs) {
        size_t left = r->len[r->cur_buf] - r->cur_off;
        if (left == 0) { r->cur_buf++; r->cur_off = 0; continue; }
        ssize_t g = recv(r->fd, (uint8_t *)r->buf[r->cur_buf] + r->cur_off,
                         left, MSG_DONTWAIT);
        if (g > 0) {
            r->cur_off += (size_t)g;
            r->done_bytes[r->cur_buf] = r->cur_off;
            if (r->cur_off == r->len[r->cur_buf]) { r->cur_buf++; r->cur_off = 0; }
            continue;
        }
        if (g == 0) return -1;                       /* peer closed */
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        return -1;
    }
    return 1;
}

/* progress FIFO heads until the stream stalls; returns 1 when the
 * caller's own request completed (caller finishes it), 0 pending, -1 err.
 * ANY test call drives BOTH directions: NCCL may poll requests in any
 * order, and gating progress to the tested request starves the head when
 * several chunks are pipelined (the 16 MB hang). */
static int tcp_advance(struct umt_ep *ep, int is_send, umt_req_t *mine)
{
    for (;;) {
        umt_req_t *h = is_send ? ep->tcp_sqh : ep->tcp_rqh;
        if (!h) return 0;
        int rc = is_send ? tcp_progress_send(h) : tcp_progress_recv(h);
        if (rc < 0) { h->failed = 1; return -1; }
        if (rc == 0) return 0;
        tcp_fifo_pop(ep, h, is_send);
        if (getenv("UMT_TRACE_TCP"))
            fprintf(stderr, "umt[tp] done %s len=%zu\n",
                    is_send ? "send" : "recv", h->len[0]);
        h->tcp_done = 1;            /* deferred free: NCCL still holds the
                                       handle and will test() it itself */
        if (h == mine) return 1;
    }
}

static int tcp_test(umt_req_t *r, int *done, size_t *sizes)
{
    *done = 0;
    int is_send = r->kind == UMT_REQ_TCP_SEND;
    struct umt_ep *ep = r->ep;
    int rc;
    pthread_mutex_lock(&ep->tcp_lock);
    if (r->tcp_done) {
        rc = 1;
        pthread_mutex_unlock(&ep->tcp_lock);
    } else {
        rc = tcp_advance(ep, is_send, r);
        if (rc == 0)                  /* drive the opposite direction too */
            tcp_advance(ep, !is_send, r);
        pthread_mutex_unlock(&ep->tcp_lock);
    }
    if (rc < 0) { r->failed = 1; *done = 1; return -1; }
    if (rc == 1) {
        if (sizes) {
            if (is_send) sizes[0] = r->len[0];
            else for (int i = 0; i < r->nbufs; i++) sizes[i] = r->done_bytes[i];
        }
        *done = 1;
        free(r);
    }
    return 0;
}

/* ------------------------------------------ frame protocol (hybrid) */

#define UMT_FHDR_MAGIC 0x554D5446u          /* "UMTF" */
#define UMT_FHDR_BYTES 16
#define UMT_F_INLINE  0u
#define UMT_F_TCP     1u
#define UMT_F_TCPM    2u          /* striped across the stream pool */
#define UMT_F_RSLOTS  16

static void fhdr_write(void *dst, uint32_t kind, uint64_t len)
{
    uint32_t *p = dst;
    p[0] = UMT_FHDR_MAGIC;
    p[1] = kind;
    ((uint64_t *)dst)[1] = len;
}

/* exact ring-slot wr_id test: 0xf0 in the TOP byte (ring ids are
 * 0xf000000000000000|i). A plain nibble mask also matched ARM64 heap
 * pointers at 0xfb../0xfc.. and silently dropped their send WCs. */
static int ring_slot_of(uint64_t id, int n)
{
    if ((id & 0xff00000000000000ull) != 0xf000000000000000ull) return -1;
    uint64_t i = id & 0x00ffffffffffffffull;
    return i < (uint64_t)n ? (int)i : -1;
}

/* parse a ring slot header; returns kind, fills *len */
static uint32_t fhdr_parse(const void *src, uint64_t *len)
{
    const uint32_t *p = src;
    *len = ((const uint64_t *)src)[1];
    return p[1];
}

/* allocate frame state at READY (ring MR, arena, free lists) */
static int frame_setup(struct umt_ep *ep)
{
    if (ep->rring) return 0;
    const char *te = getenv("UMT_HYBRID_THRESH");
    ep->fthresh = te ? (size_t)strtoull(te, NULL, 0) : (size_t)65536;
    if (ep->fthresh == 0) ep->fthresh = 1;
    ep->rslot_sz = UMT_FHDR_BYTES + ep->fthresh;
    ep->rslot_n = UMT_F_RSLOTS;
    ep->rring = malloc(ep->rslot_sz * ep->rslot_n);
    ep->slot_busy = calloc(ep->rslot_n, sizeof(int));
    ep->sarena = malloc(ep->rslot_sz * 16);
    ep->sfree = malloc(16 * sizeof(int));
    if (!ep->rring || !ep->slot_busy || !ep->sarena || !ep->sfree)
        return -1;
    ep->rring_mr = umt_reg_mr_ep(ep, ep->rring, ep->rslot_sz * ep->rslot_n);
    ep->sarena_mr = umt_reg_mr_ep(ep, ep->sarena, ep->rslot_sz * 16);
    if (!ep->rring_mr || !ep->sarena_mr) return -1;
    ep->sfree_n = 16;
    for (int i = 0; i < 16; i++) ep->sfree[i] = 15 - i;   /* stack */
    /* post the full ring: the RDMA "socket buffer" — bilateral sends
     * never face an empty RQ, which also unlocks NCCL Simple */
    struct ibv_recv_wr w, *bad = NULL;
    struct ibv_sge sg;
    memset(&w, 0, sizeof w);
    for (int i = 0; i < ep->rslot_n; i++) {
        memset(&sg, 0, sizeof sg);
        sg.addr = (uint64_t)(uintptr_t)((uint8_t *)ep->rring
                                        + (size_t)i * ep->rslot_sz);
        sg.length = (uint32_t)ep->rslot_sz;
        sg.lkey = umt_mr_lkey(ep->rring_mr);
        w.wr_id = 0xf000000000000000ull | (uint64_t)i; /* bit-60 ring marker */
        w.sg_list = &sg;
        w.num_sge = 1;
        if (ibv_post_recv(ep->qp, &w, &bad)) return -1;
    }
    /* multi-stream pool: negotiate from the exchange (initiator's env
     * wins; the acceptor adopts) and open the initiator's sockets now.
     * The stepper in frame_progress finishes connect/tag/accept. */
    {
        const char *se = getenv("UMT_STREAMS");
        int want = se ? atoi(se) : 4;
        if (want < 0) want = 0;
        if (want > UMT_MAX_STREAMS) want = UMT_MAX_STREAMS;
        if (ep->is_init) {
            ep->nstreams = want;
            ep->tag = ep->mine.tag;
        } else {
            ep->nstreams = (int)ep->peer.nstreams;
            ep->tag = ep->peer.tag;
            DBG("streams: acceptor expecting k=%d tag=%llx slsn=%d",
                ep->nstreams, (unsigned long long)ep->tag,
                ep->slsn ? ep->slsn->port : -1);
            if (ep->nstreams > UMT_MAX_STREAMS) ep->nstreams = UMT_MAX_STREAMS;
            if (ep->nstreams < 0) ep->nstreams = 0;
        }
        const char *be = getenv("UMT_STREAM_BLK");
        ep->sblk = be ? (size_t)strtoull(be, NULL, 0) : (size_t)UMT_STREAM_BLK_DEF;
        if (ep->sblk < 4096) ep->sblk = 4096;
        pthread_mutex_init(&ep->smu, NULL);
        pthread_cond_init(&ep->scv, NULL);
        for (int i = 0; i < UMT_MAX_STREAMS; i++) ep->sfd[i] = -1;
        if (ep->nstreams > 0 && ep->is_init) {
            for (int i = 0; i < ep->nstreams; i++) {
                int fd = socket(AF_INET, SOCK_STREAM, 0);
                if (fd < 0) { ep->nstreams = 0; break; }
                struct sockaddr_in a;
                memset(&a, 0, sizeof a);
                a.sin_family = AF_INET;
                inet_pton(AF_INET, ep->peer_ip, &a.sin_addr);
                a.sin_port = htons((uint16_t)ep->peer.stport);
                set_nonblock(fd, 1);
                int rc = connect(fd, (struct sockaddr *)&a, sizeof a);
                if (rc == 0) ep->sconn[i] = 0;          /* stepper sends tag */
                else if (errno == EINPROGRESS) ep->sconn[i] = 0;
                else {
                    DBG("streams: open connect err=%d i=%d -> pool disabled",
                        errno, i);
                    close(fd); ep->nstreams = 0; break;
                }
                ep->sfd[i] = fd;
            }
            ep->sinit_done = 1;
            DBG("streams: init pool k=%d tag=%llx blk=%zu peer=%s:%u",
                ep->nstreams, (unsigned long long)ep->tag, ep->sblk,
                ep->peer_ip, ep->peer.stport);
        }
    }
    return 0;
}

/* byte k of the 16-byte stream tag {u64 tag; u32 id; u32 0} */
static uint8_t stag_byte(struct umt_ep *ep, int i, int k)
{
    if (k < 8) return (uint8_t)(ep->tag >> (8 * k));
    if (k < 12) return (uint8_t)((uint32_t)i >> (8 * (k - 8)));
    return 0;
}

static void stream_cfg(int fd)
{
    int one = 1, bufsz = 4 << 20;
    set_nonblock(fd, 1);
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsz, sizeof bufsz);
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsz, sizeof bufsz);
}

/* drive the stream pool toward readiness; must run under tcp_lock */
static void stream_worker_spawn(struct umt_ep *ep);

static void stream_pool_progress(struct umt_ep *ep)
{
    if (ep->nstreams <= 0) return;
    if (ep->is_init) {
        for (int i = 0; i < ep->nstreams; i++) {
            if (ep->sfd[i] < 0 || ep->sconn[i]) continue;
            struct pollfd p = { .fd = ep->sfd[i], .events = POLLOUT };
            if (poll(&p, 1, 0) != 1) continue;
            int err = 0;
            socklen_t el = sizeof err;
            getsockopt(ep->sfd[i], SOL_SOCKET, SO_ERROR, &err, &el);
            if (err) {
                DBG("streams: connect FAILED i=%d err=%d -> pool disabled",
                    i, err);
                close(ep->sfd[i]); ep->sfd[i] = -1; ep->nstreams = 0; return;
            }
            /* send the 16-byte tag, partial-safe via a byte cursor */
            while (ep->stagn[i] < 16) {
                uint8_t b = stag_byte(ep, i, ep->stagn[i]);
                ssize_t w = send(ep->sfd[i], &b, 1, MSG_NOSIGNAL);
                if (w > 0) { ep->stagn[i] += (int)w; continue; }
                if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                close(ep->sfd[i]); ep->sfd[i] = -1; ep->nstreams = 0; return;
            }
            if (ep->stagn[i] == 16) { stream_cfg(ep->sfd[i]); ep->sconn[i] = 1; }
        }
        return;
    }
    /* acceptor: pull tagged stream connections off the dedicated
     * stream listener (never the NCCL main listener) */
    if (ep->sacc_done) return;
    if (!ep->slsn) return;
    for (;;) {
        struct sockaddr_in ca;
        socklen_t cl = sizeof ca;
        int fd = accept(ep->slsn->lfd, (struct sockaddr *)&ca, &cl);
        if (fd < 0) break;
        if (ep->spend_n == ep->spend_cap) {
            int nc = ep->spend_cap ? ep->spend_cap * 2 : 8;
            struct umt_spend *np = realloc(ep->spend, (size_t)nc * sizeof *np);
            if (!np) { close(fd); continue; }
            ep->spend = np;
            ep->spend_cap = nc;
        }
        set_nonblock(fd, 1);
        ep->spend[ep->spend_n].fd = fd;
        ep->spend[ep->spend_n].n = 0;
        ep->spend_n++;
    }
    int got = 0;
    for (int s = 0; s < ep->spend_n; ) {
        struct umt_spend *sp = &ep->spend[s];
        while (sp->n < 16) {
            ssize_t r = recv(sp->fd, sp->buf + sp->n, 16 - sp->n, 0);
            if (r > 0) { sp->n += (int)r; continue; }
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
            sp->n = -1;               /* dead: drop below */
            break;
        }
        int drop = 0;
        if (sp->n == 16) {
            uint64_t tag;
            uint32_t id;
            memcpy(&tag, sp->buf, 8);
            memcpy(&id, sp->buf + 8, 4);
            if (tag == ep->tag && (int)id < ep->nstreams && ep->sfd[id] < 0) {
                ep->sfd[id] = sp->fd;
                stream_cfg(sp->fd);
                ep->sconn[id] = 1;
            } else {
                DBG("streams: foreign conn tag=%llx want=%llx id=%u",
                    (unsigned long long)tag, (unsigned long long)ep->tag, id);
                close(sp->fd);        /* foreign or duplicate connection */
            }
            drop = 1;
        } else if (sp->n < 0) {
            close(sp->fd);
            drop = 1;
        }
        if (drop) {
            ep->spend[s] = ep->spend[ep->spend_n - 1];
            ep->spend_n--;
        } else {
            s++;
        }
    }
    for (int i = 0; i < ep->nstreams; i++) if (ep->sfd[i] >= 0) got++;
    if (got == ep->nstreams) {
        ep->sacc_done = 1;
        stream_worker_spawn(ep);   /* pump: recv syscalls off the proxy */
        DBG("streams: acceptor pool complete k=%d tag=%llx",
            ep->nstreams, (unsigned long long)ep->tag);
    }
}

/* ---- per-ep socket worker ------------------------------------------
 * Initiator role: drain striped sends (send syscalls off the proxy).
 * Acceptor role: pump stream records into bounded staging (recv syscalls
 * off the proxy); the proxy's feed loop then places staged bytes.
 * Both keep per-message FIFO order; completion flags are atomics so the
 * proxy can test requests without taking the worker lock. */

static void *stream_worker(void *arg)
{
    struct umt_ep *ep = arg;
    for (;;) {
        int work = 0;
        pthread_mutex_lock(&ep->smu);
        int stop = ep->sthr_stop;
        pthread_mutex_unlock(&ep->smu);
        if (stop) break;

        if (ep->is_init) {
            /* sender: pop head, push its records, mark done */
            pthread_mutex_lock(&ep->smu);
            umt_req_t *h = ep->sqh2;
            if (h) { ep->sqh2 = h->fifo_next; if (!ep->sqh2) ep->sqt2 = NULL; h->fifo_next = NULL; }
            pthread_mutex_unlock(&ep->smu);
            if (h) {
                work = 1;
                int alldone = 1;
                for (int i = 0; i < ep->nstreams; i++) {
                    if (ep->sfd[i] < 0) {
                        /* pool not ready for this stream: the request MUST
                         * NOT complete while any stream is unattached —
                         * completing early would report a send done with
                         * its bytes never written (races pool setup) */
                        alldone = 0;
                        continue;
                    }
                    int progressed = 1;
                    while (h->s_off[i] < h->len[0] && progressed && !h->failed) {
                        progressed = 0;
                        if (h->s_rl[i] == 0) {
                            h->s_rl[i] = (h->s_off[i] + ep->sblk <= h->len[0])
                                ? ep->sblk : h->len[0] - h->s_off[i];
                            h->s_sent[i] = 0;
                            h->s_hn[i] = 0;
                        }
                        if (h->s_hn[i] < 16) {
                            uint64_t roff = h->s_off[i], rlen = h->s_rl[i];
                            uint8_t hb[16];
                            memcpy(hb, &roff, 8);
                            memcpy(hb + 8, &rlen, 8);
                            ssize_t w = send(ep->sfd[i], hb + h->s_hn[i],
                                             16 - h->s_hn[i], MSG_DONTWAIT | MSG_NOSIGNAL);
                            if (w > 0) { h->s_hn[i] += (int)w; progressed = 1; continue; }
                            if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                            h->failed = 1;
                            break;
                        }
                        while (h->s_sent[i] < h->s_rl[i] && !h->failed) {
                            uint8_t *src = (uint8_t *)h->buf[0] + h->s_off[i] + h->s_sent[i];
                            ssize_t w = send(ep->sfd[i], src,
                                             h->s_rl[i] - h->s_sent[i],
                                             MSG_DONTWAIT | MSG_NOSIGNAL);
                            if (w > 0) {
                                h->s_sent[i] += (size_t)w;
                                h->done_bytes[0] += (size_t)w;
                                progressed = 1;
                                continue;
                            }
                            if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                            h->failed = 1;
                            break;
                        }
                        if (h->failed) break;
                        if (h->s_sent[i] < h->s_rl[i]) break;
                        h->s_off[i] += (size_t)ep->nstreams * ep->sblk;
                        h->s_rl[i] = 0;
                        h->s_hn[i] = 0;
                        progressed = 1;
                    }
                    if (h->failed) break;
                    if (h->s_off[i] < h->len[0]) alldone = 0;
                }
                if (alldone || h->failed) {
                    __atomic_store_n(&h->s_tdone, 1, __ATOMIC_RELEASE);
                } else {
                    /* not finished: requeue at head position (FIFO order) */
                    pthread_mutex_lock(&ep->smu);
                    h->fifo_next = ep->sqh2;
                    ep->sqh2 = h;
                    if (!ep->sqt2) ep->sqt2 = h;
                    pthread_mutex_unlock(&ep->smu);
                }
            }
        } else {
            /* pump: read stream records into bounded staging */
            for (int i = 0; i < ep->nstreams; i++) {
                if (ep->sfd[i] < 0) continue;
                pthread_mutex_lock(&ep->smu);
                int room = ep->sstaged[i] < UMT_STAGE_BLKS * ep->sblk;
                pthread_mutex_unlock(&ep->smu);
                if (!room) continue;
                for (;;) {
                    if (ep->rhdr_n[i] < 16) {
                        ssize_t g = recv(ep->sfd[i], ep->rhdr[i] + ep->rhdr_n[i],
                                         16 - ep->rhdr_n[i], MSG_DONTWAIT);
                        if (g > 0) { ep->rhdr_n[i] += (int)g; work = 1; continue; }
                        break;                    /* EAGAIN or error: next call */
                    }
                    if (ep->r_left[i] == 0) {
                        uint64_t ro, rl;
                        memcpy(&ro, ep->rhdr[i], 8);
                        memcpy(&rl, ep->rhdr[i] + 8, 8);
                        ep->r_off[i] = (size_t)ro;
                        ep->r_left[i] = (size_t)rl;
                        if (ep->r_left[i] == 0) { ep->rhdr_n[i] = 0; work = 1; continue; }
                    }
                    size_t rmax = ep->r_left[i] > ep->sblk
                        ? ep->sblk : ep->r_left[i];
                    struct umt_sblk *b = malloc(sizeof *b + rmax);
                    if (!b) break;
                    b->off = ep->r_off[i];
                    b->len = ep->r_left[i];
                    b->pos = 0;
                    b->next = NULL;
                    ssize_t g = recv(ep->sfd[i], (uint8_t *)b + sizeof *b,
                                     rmax, MSG_DONTWAIT);
                    if (g > 0) {
                        b->len = (size_t)g;      /* partial record read */
                        work = 1;
                        ep->r_off[i] += (size_t)g;
                        ep->r_left[i] -= (size_t)g;
                        if (ep->r_left[i] == 0) ep->rhdr_n[i] = 0;
                        pthread_mutex_lock(&ep->smu);
                        if (ep->stt[i]) { ep->stt[i]->next = b; ep->stt[i] = b; }
                        else { ep->sh[i] = ep->stt[i] = b; }
                        ep->sstaged[i] += b->len;
                        pthread_mutex_unlock(&ep->smu);
                        pthread_mutex_lock(&ep->smu);
                        int still = ep->sstaged[i] < UMT_STAGE_BLKS * ep->sblk;
                        pthread_mutex_unlock(&ep->smu);
                        if (!still) break;
                        continue;
                    }
                    free(b);
                    break;
                }
            }
        }
        if (!work) {
            struct pollfd p[UMT_MAX_STREAMS];
            int n = 0;
            for (int i = 0; i < ep->nstreams; i++) {
                if (ep->sfd[i] < 0) continue;
                p[n].fd = ep->sfd[i];
                p[n].events = ep->is_init ? POLLOUT : POLLIN;
                p[n].revents = 0;
                n++;
            }
            if (n) poll(p, n, 1);
        }
    }
    return NULL;
}

static void stream_worker_spawn(struct umt_ep *ep)
{
    if (ep->sthr_live || ep->nstreams <= 0) return;
    ep->sthr_live = 1;
    if (pthread_create(&ep->sthr, NULL, stream_worker, ep) != 0)
        ep->sthr_live = 0;
}

/* both sides ready to stripe? */
static int stream_pool_ready(struct umt_ep *ep)
{
    if (ep->nstreams <= 0) return 1;
    if (ep->is_init) {
        for (int i = 0; i < ep->nstreams; i++)
            if (!ep->sconn[i]) return 0;
        return 1;
    }
    return ep->sacc_done;
}

/* striped placement: map message offset m of the event onto the recv
 * request's buffer chain, starting from the event's recorded base */
static size_t place_at(umt_req_t *rr, struct umt_fevent *e, size_t m,
                       int *pb, size_t *po)
{
    int b = e->base_buf;
    size_t o = e->base_off + m;
    while (b < rr->nbufs) {
        if (o < rr->len[b]) { *pb = b; *po = o; return rr->len[b] - o; }
        o -= rr->len[b];
        b++;
    }
    return 0;                          /* past the posted group: wait */
}

/* advance the request cursor to the message end (m = message length) and
 * stamp per-buffer delivered sizes along the way */
static void place_seek(umt_req_t *rr, struct umt_fevent *e, size_t m)
{
    int b = e->base_buf;
    size_t o = e->base_off + m;
    while (b < rr->nbufs) {
        if (o < rr->len[b]) {
            rr->done_bytes[b] = o;
            rr->cur_buf = b;
            rr->cur_off = o;
            return;
        }
        rr->done_bytes[b] = rr->len[b];
        o -= rr->len[b];
        b++;
    }
    rr->cur_buf = rr->nbufs;
    rr->cur_off = 0;
}

/* bytes stream i carries for a message of `len` under the striping rule
 * (block j on stream j%k, block size blk). Both sides compute the same
 * share, which lets the receiver stop reading a stream exactly at the
 * message boundary instead of consuming the NEXT message's records —
 * senders pipeline messages, and offsets restart at 0 per message. */
static size_t stream_share(size_t len, size_t blk, int i, int k)
{
    size_t tot = 0;
    for (size_t off = (size_t)i * blk; off < len; off += (size_t)k * blk)
        tot += (off + blk <= len) ? blk : len - off;
    return tot;
}

static int sarena_pop(struct umt_ep *ep)
{
    if (ep->sfree_n == 0) return -1;
    return ep->sfree[--ep->sfree_n];
}

static void sarena_push(struct umt_ep *ep, int i)
{
    if (ep->sfree_n < 16) ep->sfree[ep->sfree_n++] = i;
}

static void fev_push(struct umt_ep *ep, struct umt_fevent *e)
{
    e->next = NULL;
    if (ep->fevt) { ep->fevt->next = e; ep->fevt = e; }
    else { ep->fevh = ep->fevt = e; }
}

umt_req_t *umt_frame_isend(umt_ep_t *ep, void *buf, size_t len)
{
    static int tr = -1;
    if (tr < 0) tr = getenv("UMT_TRACE_TCP") != NULL;
    if (!ep || ep->state != UMT_CS_READY) return NULL;
    if (frame_setup(ep) != 0) return NULL;
    umt_req_t *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->kind = UMT_REQ_F_SEND;
    r->ep = ep;
    r->len[0] = len;
    /* ncclNet is a MESSAGE protocol (net_socket.cc ncclNetSocketTest):
     * every isend — including len==0 — is one length-carried message, and
     * each posted irecv consumes exactly one message, completing with
     * sizes = that message's actual length. NCCL Simple posts full slices
     * (e.g. 1 MiB) while the peer's GPU enqueues the true step sizes (8,
     * 0, 0 ...); zero-length ack steps therefore MUST emit their empty
     * frame so the peer's posted recv completes with sizes=0. Dropping
     * them from the wire (an earlier attempt) wedges the recv machine. */
    if (tr) fprintf(stderr, "umt[fr] isend len=%zu path=%s\n", len,
                    len <= ep->fthresh ? "inline" : "tcp");
    if (len <= ep->fthresh) {
        pthread_mutex_lock(&ep->tcp_lock);
        int slot = sarena_pop(ep);
        if (slot < 0) {
            pthread_mutex_unlock(&ep->tcp_lock);
            free(r);
            return NULL;
        }
        void *dst = (uint8_t *)ep->sarena + (size_t)slot * ep->rslot_sz;
        fhdr_write(dst, UMT_F_INLINE, len);
        memcpy((uint8_t *)dst + UMT_FHDR_BYTES, buf, len);
        struct ibv_sge sg;
        struct ibv_send_wr w, *bad = NULL;
        memset(&sg, 0, sizeof sg);
        sg.addr = (uint64_t)(uintptr_t)dst;
        sg.length = (uint32_t)(UMT_FHDR_BYTES + len);
        sg.lkey = umt_mr_lkey(ep->sarena_mr);
        memset(&w, 0, sizeof w);
        w.wr_id = (uintptr_t)r;
        w.opcode = IBV_WR_SEND;
        w.sg_list = &sg;
        w.num_sge = 1;
        w.send_flags = IBV_SEND_SIGNALED |
                       ((UMT_FHDR_BYTES + len <= UMT_INLINE_MAX)
                            ? IBV_SEND_INLINE : 0);
        if (ibv_post_send(ep->qp, &w, &bad)) {
            sarena_push(ep, slot);
            pthread_mutex_unlock(&ep->tcp_lock);
            free(r);
            return NULL;
        }
        r->fd = slot;                       /* arena slot to free at WC */
        r->rdma_done = 0;
        pthread_mutex_unlock(&ep->tcp_lock);
    } else {
        /* 16B inline notice over RDMA, payload over TCP: striped across
         * the stream pool (fd=-2, TCPM notice) when it exists, else the
         * single rendezvous socket (fd=-1) */
        uint8_t hdr[UMT_FHDR_BYTES];
        /* striped ONLY when the pool is confirmed ready on this side: the
         * notice kind is per-message, so a not-yet-formed (or failed)
         * pool silently falls back to the legacy single-socket path —
         * a TCPM notice with no streams behind it deadlocks the peer */
        int striped = ep->nstreams > 0 && ep->is_init && stream_pool_ready(ep);
        fhdr_write(hdr, striped ? UMT_F_TCPM : UMT_F_TCP, len);
        struct ibv_sge sg;
        struct ibv_send_wr w, *bad = NULL;
        memset(&sg, 0, sizeof sg);
        sg.addr = (uint64_t)(uintptr_t)hdr;
        sg.length = UMT_FHDR_BYTES;
        sg.lkey = 0;
        memset(&w, 0, sizeof w);
        w.wr_id = (uintptr_t)r;
        w.opcode = IBV_WR_SEND;
        w.sg_list = &sg;
        w.num_sge = 1;
        w.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        pthread_mutex_lock(&ep->tcp_lock);
        if (ibv_post_send(ep->qp, &w, &bad)) {
            pthread_mutex_unlock(&ep->tcp_lock);
            free(r);
            return NULL;
        }
        r->buf[0] = buf;
        r->rdma_done = 0;
        r->done_bytes[0] = 0;
        if (striped) {
            r->fd = -2;
            r->s_tdone = 0;
            for (int i = 0; i < UMT_MAX_STREAMS; i++) {
                r->s_off[i] = (size_t)i * ep->sblk;   /* block j on stream j%k */
                r->s_hn[i] = 0;
                r->s_rl[i] = 0;
                r->s_sent[i] = 0;
            }
            /* hand to the per-ep sender worker: send syscalls must not
             * ride the NCCL proxy thread (the single-core TCP ceiling) */
            stream_worker_spawn(ep);
            pthread_mutex_lock(&ep->smu);
            r->fifo_next = NULL;
            if (ep->sqt2) { ep->sqt2->fifo_next = r; ep->sqt2 = r; }
            else { ep->sqh2 = ep->sqt2 = r; }
            pthread_mutex_unlock(&ep->smu);
        } else {
            r->fd = -1;
            tcp_fifo_push(ep, r, 1);        /* legacy: proxy-thread socket */
        }
        pthread_mutex_unlock(&ep->tcp_lock);
    }
    return r;
}

umt_req_t *umt_frame_irecv_group(umt_ep_t *ep, int n, void **bufs,
                                 size_t *lens)
{
    static int tr2 = -1;
    if (tr2 < 0) tr2 = getenv("UMT_TRACE_TCP") != NULL;
    if (!ep || ep->state != UMT_CS_READY || n < 1 || n > UMT_MAX_GROUP)
        return NULL;
    if (frame_setup(ep) != 0) return NULL;
    umt_req_t *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->kind = UMT_REQ_F_RECV;
    r->ep = ep;
    r->nbufs = n;
    for (int i = 0; i < n; i++) {
        r->buf[i] = bufs[i];
        r->len[i] = lens[i];
    }
    r->cur_buf = 0;
    r->cur_off = 0;
    {
        size_t tot = 0;
        for (int i = 0; i < n; i++) tot += lens[i];
        if (tot == 0)
            r->cur_buf = n;      /* empty recv: done at once, no event */
    }
    if (tr2) {
        size_t tot = 0;
        for (int i = 0; i < n; i++) tot += lens[i];
        fprintf(stderr, "umt[fr] irecv n=%d tot=%zu ep=%p r=%p\n", n, tot, ep, r);
    }
    pthread_mutex_lock(&ep->tcp_lock);
    r->fifo_next = NULL;
    if (ep->frqt) { ep->frqt->fifo_next = r; ep->frqt = r; }
    else { ep->frqh = ep->frqt = r; }
    pthread_mutex_unlock(&ep->tcp_lock);
    return r;
}

static void frame_post_slot(struct umt_ep *ep, int i)
{
    struct ibv_recv_wr w, *bad = NULL;
    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = (uint64_t)(uintptr_t)((uint8_t *)ep->rring
                                    + (size_t)i * ep->rslot_sz);
    sg.length = (uint32_t)ep->rslot_sz;
    sg.lkey = umt_mr_lkey(ep->rring_mr);
    memset(&w, 0, sizeof w);
    w.wr_id = 0xf000000000000000ull | (uint64_t)i;
    w.sg_list = &sg;
    w.num_sge = 1;
    (void)ibv_post_recv(ep->qp, &w, &bad);
    ep->slot_busy[i] = 0;
}

/* the heart: drain CQs, ring WC -> events, events -> current recv,
 * send-WC -> send completion. Called under tcp_lock from any frame
 * test(). Bounded per call (poll cadence owned by NCCL proxy). */
static int frame_progress(struct umt_ep *ep)
{
    static int tr = -1;
    if (tr < 0) tr = getenv("UMT_TRACE_TCP") != NULL;
    struct ibv_wc wc;
    int n;
    stream_pool_progress(ep);        /* drive connect/tag/accept to ready */
    /* send completions + one-sided passthrough */
    for (n = 0; n < 32 && (n = ibv_poll_cq(ep->scq, 1, &wc)) > 0; ) {
        if (getenv("UMT_TRACE_CQ"))
            fprintf(stderr, "umt[cq] scq wc id=%llx opcode=%d status=%d qp=%u\n",
                    (unsigned long long)wc.wr_id, wc.opcode, wc.status,
                    ep->mine.qp_num);
        if (wc.status != IBV_WC_SUCCESS) return -1;
        if (wc.wr_id == 0) {                     /* one-sided passthrough */
            if (ep->rdma_posted > 0) ep->rdma_posted--;
            continue;
        }
        if (ring_slot_of(wc.wr_id, ep->rslot_n) >= 0) continue; /* rcq spillover */
        umt_req_t *sr = (umt_req_t *)(uintptr_t)wc.wr_id;
        if (sr->kind == UMT_REQ_F_SEND) {
            if (sr->fd >= 0) sarena_push(ep, sr->fd);
            sr->rdma_done = 1;
        }
        n++;
    }
    if (n < 0) return -1;
    /* drain tcp send FIFO (payload of large frame sends) */
    while (ep->tcp_sqh) {
        umt_req_t *h = ep->tcp_sqh;
        if (h->kind != UMT_REQ_F_SEND) break;
        if (h->fd == -2) {
            /* striped sends belong to the per-ep worker thread; they are
             * queued at isend time and never appear in this FIFO (the
             * skip guards against legacy interleavings) */
            if (ep->nstreams <= 0) { h->failed = 1; return -1; }
            break;
            (void)h;
        } else {
            while (h->done_bytes[0] < h->len[0]) {
                ssize_t w = send(ep->sock,
                                 (uint8_t *)h->buf[0] + h->done_bytes[0],
                                 h->len[0] - h->done_bytes[0], MSG_DONTWAIT);
                if (w > 0) { h->done_bytes[0] += (size_t)w; continue; }
                if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                return -1;
            }
            if (h->done_bytes[0] >= h->len[0]) tcp_fifo_pop(ep, h, 1);
            else break;
        }
    }
    /* ring recv completions -> ordered events */
    for (n = 0; n < 32 && (n = ibv_poll_cq(ep->rcq, 1, &wc)) > 0; ) {
        if (getenv("UMT_TRACE_CQ"))
            fprintf(stderr, "umt[cq] rcq wc id=%llx len=%u status=%d qp=%u\n",
                    (unsigned long long)wc.wr_id, wc.byte_len, wc.status,
                    ep->mine.qp_num);
        if (wc.status != IBV_WC_SUCCESS) return -1;
        int i = ring_slot_of(wc.wr_id, ep->rslot_n);
        if (i < 0) continue;                     /* not a ring slot */

        uint64_t len = 0;
        uint32_t kind = fhdr_parse((uint8_t *)ep->rring
                                   + (size_t)i * ep->rslot_sz, &len);
        struct umt_fevent *e = malloc(sizeof *e);
        if (!e) return -1;
        memset(e, 0, sizeof *e);
        e->base_buf = -1;
        if (kind == UMT_F_TCP || kind == UMT_F_TCPM) {
            e->is_tcp = 1;
            e->striped = (kind == UMT_F_TCPM);
            e->tcp_left = len;
            frame_post_slot(ep, i);             /* slot reusable now */
        } else {
            e->is_tcp = 0;
            e->slot = i;
            e->off = UMT_FHDR_BYTES;
            e->len = len;
            ep->slot_busy[i] = 1;               /* data pending consume */
        }
        fev_push(ep, e);
        if (tr) fprintf(stderr, "umt[fr] ev ep=%p kind=%u len=%lu slot=%d\n",
                        ep, kind, (unsigned long)len, i);
        n++;
    }
    if (n < 0) return -1;
    /* feed the current recv from the event FIFO. ncclNet is a MESSAGE
     * protocol (stock net_socket.cc exchanges a size header per message):
     * one posted irecv consumes exactly ONE wire message and completes
     * with sizes = that message's actual length — NCCL Simple posts full
     * slices (e.g. 1 MiB, enqueue.cc sets nbytes = stepSize*sliceSteps
     * regardless of collective size) while peers send true step sizes,
     * including zero-length acks. The loop therefore STOPS at each
     * consumed message boundary: letting one recv absorb several queued
     * messages (the earlier while-loop shape) desynchronizes the stream —
     * recvs complete, their events are spent, later recvs starve with
     * the wire already quiet. */
    umt_req_t *rr = ep->frqh;
    while (rr && ep->fevh && rr->cur_buf < rr->nbufs) {
        struct umt_fevent *e = ep->fevh;
        size_t want = rr->len[rr->cur_buf] - rr->cur_off;
        int msg_done = 0;                /* current message fully consumed */
        if (want == 0 && !e->is_tcp && e->len == 0) {
            /* bilateral: an empty message completes a boundary-aligned
             * recv (sizes = bytes so far), exactly as a zero-length send
             * consumes a posted recv WR in verbs */
            frame_post_slot(ep, e->slot);
            ep->fevh = e->next;
            if (!ep->fevh) ep->fevt = NULL;
            free(e);
            msg_done = 1;
        } else if (want == 0) {
            /* buffer closed by an earlier message this call; the head
             * event belongs to the NEXT buffer */
            rr->done_bytes[rr->cur_buf] = rr->cur_off;
            rr->cur_buf++;
            rr->cur_off = 0;
            continue;
        } else if (e->striped) {
            /* TCPM: assemble self-describing block records from the
             * stream pool; blocks arrive in any order (offsets are
             * absolute within the message), and a stream pauses when no
             * posted buffer room exists — bytes stay in its kernel buf */
            if (e->base_buf < 0) {
                e->base_buf = rr->cur_buf;
                e->base_off = rr->cur_off;
                e->len = e->tcp_left;        /* message length, for seek */
            }
            for (int i = 0; i < ep->nstreams && e->tcp_left > 0; i++) {
                if (ep->sfd[i] < 0) continue;
                size_t sh = stream_share(e->len, ep->sblk, i, ep->nstreams);
                for (;;) {
                    /* stop at this message's boundary: staged blocks past
                     * the share belong to the NEXT message */
                    if (ep->s_rv[i] >= sh) break;
                    pthread_mutex_lock(&ep->smu);
                    struct umt_sblk *b = ep->sh[i];
                    pthread_mutex_unlock(&ep->smu);
                    if (!b) break;            /* pump hasn't caught up */
                    if (b->off + (b->len - b->pos) > e->len + 0 &&
                        b->off >= e->len)
                        return -1;            /* record escapes message */
                    int pb;
                    size_t po;
                    size_t win = place_at(rr, e, b->off, &pb, &po);
                    if (win == 0) break;      /* no posted room: wait */
                    size_t avail = b->len - b->pos;
                    size_t take = win < avail ? win : avail;
                    memcpy((uint8_t *)rr->buf[pb] + po,
                           (uint8_t *)b + sizeof *b + b->pos, take);
                    b->pos += take;
                    ep->s_rv[i] += take;
                    e->tcp_left -= take;
                    if (b->pos == b->len) {
                        pthread_mutex_lock(&ep->smu);
                        ep->sh[i] = b->next;
                        if (!ep->sh[i]) ep->stt[i] = NULL;
                        ep->sstaged[i] -= b->len;
                        pthread_mutex_unlock(&ep->smu);
                        free(b);
                    }
                    if (ep->s_rv[i] >= sh) break;
                }
            }
            if (e->tcp_left == 0) {
                size_t mlen = e->len;
                place_seek(rr, e, mlen);
                for (int i = 0; i < UMT_MAX_STREAMS; i++) ep->s_rv[i] = 0;
                ep->fevh = e->next;
                if (!ep->fevh) ep->fevt = NULL;
                free(e);
                msg_done = 1;
            } else {
                break;                   /* mid-message: wait for streams */
            }
        } else if (e->is_tcp) {
            ssize_t g = recv(ep->sock,
                             (uint8_t *)rr->buf[rr->cur_buf] + rr->cur_off,
                             want < e->tcp_left ? want : e->tcp_left,
                             MSG_DONTWAIT);
            if (g > 0) {
                rr->cur_off += (size_t)g;
                e->tcp_left -= (size_t)g;
                if (e->tcp_left == 0) {
                    ep->fevh = e->next;
                    if (!ep->fevh) ep->fevt = NULL;
                    free(e);
                    msg_done = 1;
                }
            } else if (g == 0) {
                return -1;
            } else if (errno != EAGAIN && errno != EWOULDBLOCK) {
                return -1;
            }
        } else {
            size_t take = want < e->len ? want : e->len;
            if (take) {
                memcpy((uint8_t *)rr->buf[rr->cur_buf] + rr->cur_off,
                       (uint8_t *)ep->rring + (size_t)e->slot * ep->rslot_sz
                       + e->off, take);
                rr->cur_off += take;
                e->off += take;
                e->len -= take;
            }
            if (e->len == 0) {
                frame_post_slot(ep, e->slot);
                ep->fevh = e->next;
                if (!ep->fevh) ep->fevt = NULL;
                free(e);
                msg_done = 1;
            }
        }
        if (msg_done) {
            /* message ended: this buffer is complete at cur_off bytes
             * (place_seek already positioned the cursor for striped) */
            rr->done_bytes[rr->cur_buf] = rr->cur_off;
            rr->cur_buf++;
            rr->cur_off = 0;
        } else if (rr->cur_off == rr->len[rr->cur_buf]) {
            /* buffer filled exactly mid-message (multi-buffer group):
             * close it; the message continues into the next buffer */
            rr->done_bytes[rr->cur_buf] = rr->cur_off;
            rr->cur_buf++;
            rr->cur_off = 0;
        } else {
            break;                        /* mid-message: wait for bytes */
        }
    }
    if (rr && rr->cur_buf >= rr->nbufs) {
        rr->tcp_done = 1;
        ep->frqh = rr->fifo_next;
        if (!ep->frqh) ep->frqt = NULL;
        rr->fifo_next = NULL;
        if (tr) fprintf(stderr, "umt[fr] rdone ep=%p r=%p sz=%zu\n",
                        ep, rr, rr->done_bytes[0]);
    }
    return 0;
}

/* stall watchdog: dump full frame state after a request makes no
 * progress across many test() calls (diagnoses striped-pool wedges) */
static void stall_dump(struct umt_ep *ep, umt_req_t *r)
{
    fprintf(stderr,
        "umt[stall] ep=%p init=%d k=%d sacc=%d sinit=%d r=%p kind=%d fd=%d "
        "db=%zu len=%zu rdone=%d\n",
        ep, ep->is_init, ep->nstreams, ep->sacc_done, ep->sinit_done, r,
        r->kind, r->fd, r->done_bytes[0], r->len[0], r->rdma_done);
    for (int i = 0; i < ep->nstreams; i++)
        fprintf(stderr, "umt[stall]  stream %d fd=%d conn=%d hn=%d "
                "r_off=%zu r_left=%zu s_rv=%zu\n",
                i, ep->sfd[i], ep->sconn[i], ep->rhdr_n[i], ep->r_off[i],
                ep->r_left[i], ep->s_rv[i]);
    if (r->kind == UMT_REQ_F_SEND && r->fd == -2)
        for (int i = 0; i < ep->nstreams; i++)
            fprintf(stderr, "umt[stall]  sreq stream %d s_off=%zu s_hn=%d "
                    "s_rl=%zu s_sent=%zu\n",
                    i, r->s_off[i], r->s_hn[i], r->s_rl[i], r->s_sent[i]);
    {
        int n = 0;
        for (struct umt_fevent *e = ep->fevh; e && n < 6; e = e->next, n++)
            fprintf(stderr, "umt[stall]  ev%d tcp=%d striped=%d left=%zu "
                    "len=%zu base=(%d,%zu)\n",
                    n, e->is_tcp, e->striped, e->tcp_left, e->len,
                    e->base_buf, e->base_off);
        n = 0;
        for (umt_req_t *p = ep->frqh; p && n < 4; p = p->fifo_next, n++)
            fprintf(stderr, "umt[stall]  frq%d nbufs=%d cur=%d off=%zu "
                    "len0=%zu done=%d\n",
                    n, p->nbufs, p->cur_buf, p->cur_off, p->len[0],
                    p->tcp_done);
        n = 0;
        for (umt_req_t *p = ep->tcp_sqh; p && n < 4; p = p->fifo_next, n++)
            fprintf(stderr, "umt[stall]  sq%d fd=%d db=%zu len=%zu rdone=%d\n",
                    n, p->fd, p->done_bytes[0], p->len[0], p->rdma_done);
    }
}

static int frame_test(umt_req_t *r, int *done, size_t *sizes)
{
    static int tt = -1;
    if (tt < 0) tt = getenv("UMT_TRACE_TCP") != NULL;
    *done = 0;
    struct umt_ep *ep = r->ep;
    if (tt) fprintf(stderr, "umt[fr] test kind=%d rdma_done=%d db=%zu/%zu\n",
                    r->kind, r->rdma_done, r->done_bytes[0], r->len[0]);
    pthread_mutex_lock(&ep->tcp_lock);
    int prc = frame_progress(ep);
    int ready = 0;
    {
        if (r->st_db == r->done_bytes[0] + (r->tcp_done ? (size_t)1 : 0)) {
            if (++r->st_n == 100000) stall_dump(ep, r);
        } else {
            r->st_db = r->done_bytes[0] + (r->tcp_done ? (size_t)1 : 0);
            r->st_n = 0;
        }
    }
    if (r->failed) {
        pthread_mutex_unlock(&ep->tcp_lock);
        *done = 1;
        return -1;
    }
    if (prc == 0) {
        if (r->kind == UMT_REQ_F_SEND) {
            if (r->fd == -2)
                ready = r->rdma_done &&
                        __atomic_load_n(&r->s_tdone, __ATOMIC_ACQUIRE);
            else if (r->fd == -1)
                ready = r->rdma_done && r->done_bytes[0] >= r->len[0];
            else
                ready = r->rdma_done;
        } else {
            ready = r->tcp_done;
        }
    }
    pthread_mutex_unlock(&ep->tcp_lock);
    if (prc < 0 || ready < 0) { r->failed = 1; *done = 1; return -1; }
    if (ready) {
        if (sizes) {
            if (r->kind == UMT_REQ_F_SEND) sizes[0] = r->len[0];
            else for (int i = 0; i < r->nbufs; i++)
                sizes[i] = r->done_bytes[i];
        }
        *done = 1;
        free(r);
    }
    return 0;
}

/* ------------------------------------------- kv completion semantics */

/* Post an 8-byte RDMA WRITE of `seq` to the exporter's flag word. Inline:
 * the value is copied into the WQE at post time, so a caller stack address
 * is safe. Posting after the payload WRs is the ordering contract (RC). */
int umt_kv_flag_post(umt_ep_t *ep, uint64_t flag_remote_addr,
                     uint32_t remote_rkey, uint64_t seq)
{
    if (!ep || ep->state != UMT_CS_READY) return -3;
    uint64_t val = seq;
    struct ibv_sge sg;
    memset(&sg, 0, sizeof sg);
    sg.addr = (uint64_t)(uintptr_t)&val;
    sg.length = 8;
    sg.lkey = 0;                                /* inline: no MR lookup */
    struct ibv_send_wr w;
    struct ibv_send_wr *bad = NULL;
    memset(&w, 0, sizeof w);
    w.wr_id = 0;                                /* one-sided: no per-req tracking */
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &sg;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = flag_remote_addr;
    w.wr.rdma.rkey = remote_rkey;
    if (ibv_post_send(ep->qp, &w, &bad)) return -1;
    ep->rdma_posted++;
    return 0;
}

/* Exporter side: 1 once the flag word reached `seq` (acquire ordering, so
 * payload stores ordered before the flag are visible to the caller). */
int umt_kv_flag_done(const volatile uint64_t *flag, uint64_t seq)
{
    return __atomic_load_n((const uint64_t *)flag, __ATOMIC_ACQUIRE) >= seq;
}
