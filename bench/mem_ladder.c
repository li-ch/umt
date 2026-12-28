/*
 * mem_ladder.c — B3 memory-ladder bench: the GB10 unified-memory tiers vs
 * the remote tier one RDMA hop out (Plan A core figure).
 *
 * Local:  pointer-chase latency across a working-set sweep (cache tiers ->
 *         LPDDR), memcpy (R+W) and sequential-read bandwidth.
 * Remote: 8 B RDMA-READ latency distribution, RDMA READ/WRITE streaming
 *         bandwidth over the umt core — the same QP machinery the KV path
 *         uses, so the "remote tier" number is what an application sees.
 * One JSON line per point: {"kind":"ladder_point",...}. Server CPU stays
 * idle during remote legs (one-sided); its idle% rides the GO/FIN window.
 *
 * Run: server box: ./mem_ladder --role server
 *      client box:  ./mem_ladder --role client --peer <ip>
 * Build (in umt/): make mem_ladder
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include <time.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include "umt.h"

#define CTRL_PORT_DEFAULT 18819
#define BW_BYTES_DEFAULT (256ULL << 20)
#define REMOTE_CHUNK (1ULL << 20)
#define REMOTE_DEPTH 64
#define LAT_REPS 10000
#define LAT_WARMUP 200

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static void ts_iso(char *dst, size_t cap)
{
    struct timespec ts;
    struct tm tm;
    clock_gettime(CLOCK_REALTIME, &ts);
    gmtime_r(&ts.tv_sec, &tm);
    strftime(dst, cap, "%Y-%m-%dT%H:%M:%SZ", &tm);
}

static uint64_t xs64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x * 11400714819323198485ULL;
}

/* /proc/stat aggregate idle fraction between two calls */
struct cpustat { uint64_t total, idle; };

static int cpustat_read(struct cpustat *out)
{
    FILE *f = fopen("/proc/stat", "r");
    if (!f) return -1;
    char line[512];
    if (!fgets(line, sizeof line, f)) { fclose(f); return -1; }
    fclose(f);
    unsigned long long u, n, s, i, w, q, sq, st;
    if (sscanf(line, "cpu %llu %llu %llu %llu %llu %llu %llu %llu",
               &u, &n, &s, &i, &w, &q, &sq, &st) != 8)
        return -1;
    out->total = u + n + s + i + w + q + sq + st;
    out->idle = i + w;
    return 0;
}

static double idle_pct_between(const struct cpustat *a, const struct cpustat *b)
{
    uint64_t dt = b->total - a->total;
    uint64_t di = b->idle - a->idle;
    if (!dt) return -1;
    return 100.0 * (double)di / (double)dt;
}

/* ---------------------------------------------------------- local tiers */

/* kv_bench's xorshift pattern fill (for the --pattern A/B) */
static void fill_pat(void *buf, size_t n)
{
    uint64_t *p = buf;
    uint64_t s = 0xfeedface12345678ULL;
    for (size_t i = 0; i < n / 8; i++) p[i] = xs64(&s);
}

/* random pointer-chase over a ws-byte working set: mean ns/access */
static double chase_ws(size_t ws, uint64_t iters)
{
    size_t n = ws / 8;
    uint64_t *buf = malloc(ws);
    if (!buf) return -1;
    /* Fisher-Yates permutation with xorshift: buf[i] = j means node i
     * points at node j; the walk from 0 follows 0's cycle (expected length
     * ~n/ln(n) nodes) — random enough to defeat the prefetcher at every ws */
    for (size_t i = 0; i < n; i++) buf[i] = i;
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ ws;
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = (size_t)(xs64(&s) % (i + 1));
        uint64_t t = buf[i]; buf[i] = buf[j]; buf[j] = t;
    }
    /* close the permutation into one cycle: each node points to the node
     * that holds its index; walk via buf[p] as the next index */
    uint64_t p = 0;
    for (uint64_t i = 0; i < iters / 8; i++)   /* warm caches/TLB */
        p = buf[p];
    uint64_t t0 = now_ns();
    for (uint64_t i = 0; i < iters; i++)
        p = buf[p];
    double ns = (double)(now_ns() - t0) / (double)iters;
    volatile uint64_t sink = p;
    (void)sink;
    free(buf);
    return ns;
}

static double memcpy_bw(size_t n, int passes)
{
    uint8_t *src = malloc(n), *dst = malloc(n);
    if (!src || !dst) { free(src); free(dst); return -1; }
    memset(src, 1, n);
    double best = 0;
    for (int p = 0; p < passes; p++) {
        uint64_t t0 = now_ns();
        memcpy(dst, src, n);
        double gbps = (double)n / (double)(now_ns() - t0);
        if (gbps > best) best = gbps;
    }
    volatile uint64_t sink = dst[n / 2];
    (void)sink;
    free(src); free(dst);
    return best;                     /* bytes copied per second */
}

static double seqread_bw(size_t n, int passes)
{
    uint64_t *buf = malloc(n);
    if (!buf) return -1;
    memset(buf, 1, n);
    double best = 0;
    size_t words = n / 8;
    for (int p = 0; p < passes; p++) {
        uint64_t acc = 0;
        uint64_t t0 = now_ns();
        for (size_t i = 0; i < words; i += 8)   /* one touch per 64 B line */
            acc += buf[i];
        double gbps = (double)n / (double)(now_ns() - t0);
        if (gbps > best) best = gbps;
        if (acc == 0xdeadbeef) { volatile uint64_t s = acc; (void)s; }
    }
    free(buf);
    return best;
}

/* --------------------------------------------------------- remote tiers */

/* ---- suppressor-bisection shim: VERBATIM copy of kv_bench.c's
 * verify_window + rdma_move_multi (qps-general, fence included). Used only
 * under --kvloop to decide whether the 4.3 condition lives inside this
 * loop or in kv_bench's main flow. Delete after resolution. ---- */

static bool kv_verify_window(const void *win, size_t pat_off, size_t n, size_t *bad_word)
{
    const uint64_t *p = win;
    size_t nw = n / 8;
    uint64_t s = 0xfeedface12345678ULL;
    for (size_t i = 0; i < pat_off / 8; i++) (void)xs64(&s);
    for (size_t i = 0; i < nw; i++)
        if (p[i] != xs64(&s)) {
            if (bad_word) *bad_word = i;
            return false;
        }
    return true;
}

#define KV_QPS_MAX 8
/* variant: 0=verbatim kv loop, 1=no fence, 2=my t0 (first post), 3=both */
static int kvloop_variant = 0;
static int kv_rdma_move_multi(umt_ep_t **eps, int qps, int is_write, void *local,
                              size_t total, size_t chunk, int depth,
                              uint64_t remote_addr, uint32_t rkey, uint32_t lkey,
                              int same_addr, double *secs)
{
    size_t stripe = (size_t)qps * chunk;
    size_t rounds = (total + stripe - 1) / stripe;
    int in_flight[KV_QPS_MAX] = {0};
    int round_idx[KV_QPS_MAX] = {0};
    uint64_t t0 = 0;
    int any_posted = 0;
    size_t total_chunks = 0;
    for (int e = 0; e < qps; e++) {
        size_t last = (size_t)rounds * stripe + (size_t)e * chunk;
        size_t nch = rounds;
        if (last - chunk >= total) nch = 0;
        total_chunks += nch;
    }
    int fill_mode = total_chunks <= (size_t)qps * depth;
    if (kvloop_variant & 2) t0 = now_ns();

    for (;;) {
        int all_done = 1;
        for (int e = 0; e < qps; e++) {
            while (in_flight[e] < depth && round_idx[e] < rounds) {
                size_t off = (size_t)round_idx[e] * stripe + (size_t)e * chunk;
                if (off >= total) break;
                if (same_addr) off = 0;
                size_t n = total - off;
                if (n > chunk) n = chunk;
                uint64_t ra = remote_addr + off;
                void *la = (uint8_t *)local + off;
                int rc = is_write
                    ? umt_rdma_write(eps[e], ra, rkey, la, n, lkey, 0)
                    : umt_rdma_read(eps[e], la, n, lkey, ra, rkey, 0);
                if (rc) return -1;
                in_flight[e]++;
                round_idx[e]++;
                any_posted = 1;
                if (!fill_mode && t0 == 0) {
                    int full = 1;
                    for (int k = 0; k < qps; k++)
                        if (in_flight[k] < depth) full = 0;
                    if (full) t0 = now_ns();
                }
            }
            if (round_idx[e] < rounds &&
                ((size_t)round_idx[e] * stripe + (size_t)e * chunk) < total)
                all_done = 0;
            if (in_flight[e] > 0) all_done = 0;
        }
        if (all_done && any_posted) break;
        for (int e = 0; e < qps; e++) {
            int reaped = umt_rdma_poll(eps[e], depth);
            if (reaped < 0) return -1;
            if (reaped > 0 && fill_mode && t0 == 0) t0 = now_ns();
            in_flight[e] -= reaped;
        }
    }
    if (kvloop_variant & 1) {          /* no-fence variant: time stops here */
        *secs = (double)(now_ns() - t0) / 1e9;
        return 0;
    }
    uint8_t probe[3][16];
    uint64_t f0 = now_ns();
    umt_mr_t *tmr = umt_reg_mr(probe, sizeof probe);
    uint64_t f1 = now_ns();
    if (!tmr) return -1;
    size_t offs[3] = { 0, total / 2, total >= 32 ? total - 16 : 0 };
    for (int s = 0; s < 3; s++)
        if (umt_rdma_read(eps[s % qps], probe[s], 16, umt_mr_lkey(tmr),
                          remote_addr + offs[s], rkey, 0)) { umt_dereg_mr(tmr); return -1; }
    uint64_t f2 = now_ns();
    for (int e = 0; e < qps; e++)
        while (umt_rdma_posted(eps[e]) > 0)
            if (umt_rdma_poll(eps[e], 8) < 0) { umt_dereg_mr(tmr); return -1; }
    uint64_t f3 = now_ns();
    bool ok = true;
    for (int s = 0; s < 3; s++)
        ok = ok && kv_verify_window(probe[s], offs[s], 16, NULL);
    uint64_t f4 = now_ns();
    umt_dereg_mr(tmr);
    uint64_t f5 = now_ns();
    fprintf(stderr, "kvloop-fence: reg=%.3fms reads_post=%.3fms drain=%.3fms "
                    "verify=%.3fms dereg=%.3fms total_pass_tail=%.3fms\n",
            (f1 - f0) / 1e6, (f2 - f1) / 1e6, (f3 - f2) / 1e6,
            (f4 - f3) / 1e6, (f5 - f4) / 1e6, (f5 - f0) / 1e6);
    if (!ok) { fprintf(stderr, "kv-loop: pattern verify FAILED\n"); return -1; }
    *secs = (double)(now_ns() - t0) / 1e9;
    return 0;
}

/* one 8 B RDMA READ, completion-driven; returns ns or -1 */
static double remote_read_lat_once(umt_ep_t *ep, void *local, uint32_t lkey,
                                   uint64_t remote_addr, uint32_t rkey)
{
    uint64_t t0 = now_ns();
    if (umt_rdma_read(ep, local, 8, lkey, remote_addr, rkey, 0)) return -1;
    while (umt_rdma_posted(ep) > 0)
        if (umt_rdma_poll(ep, 1) < 0) return -1;
    return (double)(now_ns() - t0);
}

static int u64cmp(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

/* stripe `total` across one ep in chunk-sized one-sided ops, depth-limited */
static double remote_stream(umt_ep_t *ep, int is_write, void *local,
                            size_t total, uint32_t lkey,
                            uint64_t remote_addr, uint32_t rkey, int passes)
{
    double best = 0;
    size_t rounds = (total + REMOTE_CHUNK - 1) / REMOTE_CHUNK;
    for (int p = 0; p < passes; p++) {
        size_t posted = 0, done = 0;
        uint64_t t0 = now_ns();
        while (done < rounds) {
            while (posted - done < (size_t)REMOTE_DEPTH && posted < rounds) {
                size_t off = posted * REMOTE_CHUNK;
                size_t n = total - off;
                if (n > REMOTE_CHUNK) n = REMOTE_CHUNK;
                int rc = is_write
                    ? umt_rdma_write(ep, remote_addr + off, rkey,
                                     (uint8_t *)local + off, n, lkey, 0)
                    : umt_rdma_read(ep, (uint8_t *)local + off, n, lkey,
                                    remote_addr + off, rkey, 0);
                if (rc) return -1;
                posted++;
            }
            int reaped = umt_rdma_poll(ep, REMOTE_DEPTH);
            if (reaped < 0) return -1;
            done += (size_t)reaped;
        }
        double gbps = (double)total / (double)(now_ns() - t0);
        if (gbps > best) best = gbps;
    }
    return best;
}

/* -------------------------------------------------------------- ctrl */

static int ctrl_send(umt_ep_t *ep, void *buf, umt_mr_t *mr, uint64_t val)
{
    uint64_t v = val;
    memcpy(buf, &v, 8);
    umt_req_t *r = umt_isend(ep, buf, 8, umt_mr_lkey(mr));
    if (!r) return -1;
    int done = 0;
    while (!done)
        if (umt_test(r, &done, NULL) != 0) return -1;
    return 0;
}

static int ctrl_recv_wait(umt_ep_t *ep, void *buf, umt_mr_t *mr, uint64_t *out)
{
    umt_req_t *r = umt_irecv(ep, buf, 8, umt_mr_lkey(mr));
    if (!r) return -1;
    int done = 0;
    size_t sz = 0;
    while (!done)
        if (umt_test(r, &done, &sz) != 0) return -1;
    if (sz != 8) return -1;
    memcpy(out, buf, 8);
    return 0;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *role = "client", *peer = NULL;
    int port = CTRL_PORT_DEFAULT, cpu_pin = 2, kvorder = 0, nolat = 0, patfill = 0, nopreload = 0, kvloop = 0, kvv = 0;
    uint64_t bw_bytes = BW_BYTES_DEFAULT;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if (!strcmp(argv[i], "--peer") && i + 1 < argc) peer = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu_pin = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bwbytes") && i + 1 < argc) bw_bytes = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--kvorder")) kvorder = 1;
        else if (!strcmp(argv[i], "--nolat")) nolat = 1;
        else if (!strcmp(argv[i], "--pattern")) patfill = 1;
        else if (!strcmp(argv[i], "--nopreload")) nopreload = 1;
        else if (!strcmp(argv[i], "--kvloop")) kvloop = 1;
        else if (!strcmp(argv[i], "--kvloop-nofence")) { kvloop = 1; kvv = 1; }
        else if (!strcmp(argv[i], "--kvloop-myt0")) { kvloop = 1; kvv = 2; }
        else if (!strcmp(argv[i], "--kvloop-both")) { kvloop = 1; kvv = 3; }
    }
    kvloop_variant = kvv;
    if (cpu_pin >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_pin, &set);
        if (sched_setaffinity(0, sizeof set, &set))
            fprintf(stderr, "warn: pin cpu %d failed\n", cpu_pin);
    }
    if (umt_init(NULL, -1) != 0) { fprintf(stderr, "FAIL umt_init\n"); return 1; }
    char host[64] = {0};
    gethostname(host, sizeof host - 1);
    char ts[40];

    if (!strcmp(role, "server")) {
        void *img = malloc(bw_bytes);
        if (!img) return 1;
        umt_mr_t *mr;
        if (kvorder) {
            /* kv_bench's order: pin zero pages first, COW-write after ->
             * 4 KB base pages (the S6 4.3 GB/s condition) */
            mr = umt_reg_mr(img, bw_bytes);
            if (patfill) fill_pat(img, bw_bytes); else memset(img, 1, bw_bytes);
        } else {
            /* touch first: linear faults land as THP huge pages */
            if (patfill) fill_pat(img, bw_bytes); else memset(img, 1, bw_bytes);
            mr = umt_reg_mr(img, bw_bytes);
        }
        if (!mr) return 1;
        umt_lsn_t *lsn = umt_listen(0);
        if (!lsn) return 1;
        printf("server: port %d\n", umt_listen_port(lsn));
        fflush(stdout);
        umt_ep_t *ep = NULL;
        for (;;) {
            ep = umt_accept(lsn);
            if (ep) {
                (void)umt_ep_export(ep, mr);   /* must precede the handshake */
                break;
            }
        }
        while (!umt_ep_ready(ep))
            if (umt_ep_progress(ep) != 0) return 1;
        uint8_t ctrl[16];
        umt_mr_t *cmr = umt_reg_mr(ctrl, sizeof ctrl);
        uint64_t cmd = 0;
        if (ctrl_recv_wait(ep, ctrl, cmr, &cmd)) return 1;   /* GO */
        struct cpustat s0, s1;
        cpustat_read(&s0);
        if (ctrl_recv_wait(ep, ctrl, cmr, &cmd)) return 1;   /* FIN */
        cpustat_read(&s1);
        double idle = idle_pct_between(&s0, &s1);
        if (ctrl_send(ep, ctrl, cmr, *(uint64_t *)&idle)) return 1;
        printf("server: done idle=%.2f%%\n", idle);
        return 0;
    }

    /* client: local tiers first, then the remote tier against the peer */
    if (!peer) { fprintf(stderr, "client needs --peer\n"); return 1; }

    const size_t ws_list[] = { 256 << 10, 4 << 20, 64 << 20 };
    const char *ws_name[] = { "cache_ws_256k", "cache_ws_4m", "lpddr_ws_64m" };
    if (!nopreload) {
        for (unsigned w = 0; w < sizeof ws_list / sizeof ws_list[0]; w++) {
            double ns = chase_ws(ws_list[w], 3000000);
            if (ns < 0) { fprintf(stderr, "FAIL chase %zu\n", ws_list[w]); return 1; }
            ts_iso(ts, sizeof ts);
            printf("{\"kind\":\"ladder_point\",\"ts\":\"%s\",\"host\":\"%s\","
                   "\"tier\":\"local_chase\",\"ws\":%zu,\"ns_per_access\":%.2f}\n",
                   ts, host, ws_list[w], ns);
        }
        double mbw = memcpy_bw(64 << 20, 5);
        double rbw = seqread_bw(64 << 20, 3);
        ts_iso(ts, sizeof ts);
        printf("{\"kind\":\"ladder_point\",\"ts\":\"%s\",\"host\":\"%s\","
               "\"tier\":\"local_memcpy\",\"gbps\":%.3f}\n", ts, host, mbw);
        ts_iso(ts, sizeof ts);
        printf("{\"kind\":\"ladder_point\",\"ts\":\"%s\",\"host\":\"%s\","
               "\"tier\":\"local_seqread\",\"gbps\":%.3f}\n", ts, host, rbw);
    }

    /* remote tier */
    umt_ep_t *ep = umt_connect(peer, port);
    if (!ep) return 1;
    for (;;)
        if (umt_ep_progress(ep) != 0) return 1;
        else if (umt_ep_ready(ep)) break;
    uint64_t remote_addr = umt_ep_peer_vaddr(ep);
    uint32_t rkey = umt_ep_peer_rkey(ep);
    if (!rkey) { fprintf(stderr, "FAIL: server exported no region\n"); return 1; }
    void *big = malloc(bw_bytes);
    uint8_t lat8[64];
    if (!big) return 1;
    umt_mr_t *bigmr;
    if (kvorder) {
        bigmr = umt_reg_mr(big, bw_bytes);   /* kv order: 4 KB base pages */
        if (patfill) fill_pat(big, bw_bytes); else memset(big, 1, bw_bytes);
    } else {
        if (patfill) fill_pat(big, bw_bytes); else memset(big, 1, bw_bytes);
        bigmr = umt_reg_mr(big, bw_bytes);
    }
    umt_mr_t *latmr = umt_reg_mr(lat8, sizeof lat8);
    if (!bigmr || !latmr) return 1;
    uint8_t ctrl[16];
    umt_mr_t *cmr = umt_reg_mr(ctrl, sizeof ctrl);

    if (ctrl_send(ep, ctrl, cmr, 1)) return 1;                  /* GO */

    /* 8 B read latency distribution */
    if (!nolat) {
        uint64_t *lat = malloc(sizeof(uint64_t) * LAT_REPS);
        if (!lat) return 1;
        for (int i = 0; i < LAT_WARMUP; i++)
            (void)remote_read_lat_once(ep, lat8, umt_mr_lkey(latmr),
                                       remote_addr, rkey);
        for (int i = 0; i < LAT_REPS; i++) {
            double ns = remote_read_lat_once(ep, lat8, umt_mr_lkey(latmr),
                                             remote_addr, rkey);
            if (ns < 0) { fprintf(stderr, "FAIL remote lat\n"); return 1; }
            lat[i] = (uint64_t)ns;
        }
        qsort(lat, LAT_REPS, sizeof *lat, u64cmp);
        ts_iso(ts, sizeof ts);
        printf("{\"kind\":\"ladder_point\",\"ts\":\"%s\",\"host\":\"%s\","
               "\"tier\":\"remote_read8_lat\",\"reps\":%d,"
               "\"ns_p50\":%llu,\"ns_p99\":%llu,\"ns_min\":%llu,\"ns_max\":%llu}\n",
               ts, host, LAT_REPS,
               (unsigned long long)lat[LAT_REPS / 2],
               (unsigned long long)lat[LAT_REPS * 99 / 100],
               (unsigned long long)lat[0],
               (unsigned long long)lat[LAT_REPS - 1]);
        free(lat);
    }

    /* streaming R/W bandwidth (best of passes, kv_bench methodology) */
    double w_bw;
    if (kvloop) {
        /* bisection: kv_bench's exact transfer loop, ladder's process */
        double best = 0;
        for (int p = 0; p < 3; p++) {
            double s = 0;
            if (kv_rdma_move_multi(&ep, 1, 1, big, bw_bytes, 1ULL << 20, 64,
                                   remote_addr, rkey, umt_mr_lkey(bigmr), 0, &s)) {
                fprintf(stderr, "FAIL: kvloop move pass %d\n", p);
                return 1;
            }
            double g = (double)bw_bytes / s / 1e9;
            if (g > best) best = g;
        }
        w_bw = best;
    } else {
        w_bw = remote_stream(ep, 1, big, bw_bytes, umt_mr_lkey(bigmr),
                             remote_addr, rkey, 3);
    }
    /* wire-truth check: read back head/mid/tail 16 B windows and compare
     * against what we wrote (0x01 fill or the xorshift pattern) */
    {
        /* 3 x 16 B windows read back into the registered lat8 buffer */
        size_t offs[3] = { 0, bw_bytes / 2, bw_bytes >= 32 ? bw_bytes - 16 : 0 };
        for (int s = 0; s < 3; s++)
            if (umt_rdma_read(ep, lat8 + s * 16, 16, umt_mr_lkey(latmr),
                              remote_addr + offs[s], rkey, 0)) return 1;
        while (umt_rdma_posted(ep) > 0)
            if (umt_rdma_poll(ep, 8) < 0) return 1;
        int bad = 0;
        for (int s = 0; s < 3; s++) {
            const uint8_t *w = (const uint8_t *)big + offs[s];
            if (memcmp(lat8 + s * 16, w, 16)) bad++;
        }
        ts_iso(ts, sizeof ts);
        printf("{\"kind\":\"ladder_point\",\"ts\":\"%s\",\"host\":\"%s\","
               "\"tier\":\"remote_write_verify\",\"bad_windows\":%d}\n",
               ts, host, bad);
        if (bad) { fprintf(stderr, "FAIL: write verify %d/3 windows\n", bad); return 1; }
    }
    double r_bw = remote_stream(ep, 0, big, bw_bytes, umt_mr_lkey(bigmr),
                                remote_addr, rkey, 3);
    if (ctrl_send(ep, ctrl, cmr, 2)) return 1;                  /* FIN */
    uint64_t idleq = 0;
    if (ctrl_recv_wait(ep, ctrl, cmr, &idleq)) return 1;
    double idle;
    memcpy(&idle, &idleq, 8);
    ts_iso(ts, sizeof ts);
    printf("{\"kind\":\"ladder_point\",\"ts\":\"%s\",\"host\":\"%s\","
           "\"tier\":\"remote_write_bw\",\"bytes\":%llu,\"gbps\":%.3f,"
           "\"remote_idle_pct\":%.2f}\n",
           ts, host, (unsigned long long)bw_bytes, w_bw, idle);
    ts_iso(ts, sizeof ts);
    printf("{\"kind\":\"ladder_point\",\"ts\":\"%s\",\"host\":\"%s\","
           "\"tier\":\"remote_read_bw\",\"bytes\":%llu,\"gbps\":%.3f,"
           "\"remote_idle_pct\":%.2f}\n",
           ts, host, (unsigned long long)bw_bytes, r_bw, idle);
    fprintf(stderr, "ladder done host=%s: write %.3f GB/s, read %.3f GB/s, "
                    "idle %.2f%%\n", host, w_bw, r_bw, idle);
    return 0;
}
