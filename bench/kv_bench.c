/*
 * kv_bench.c — S6 / G-E one-sided KV transfer bench over the umt core.
 *
 * Moves a synthetic KV image (~1.9 GB = 8192 tokens x 225 KiB/token, a
 * 4x-oversize stress payload vs the real 56 KiB/token Qwen2.5-7B GQA
 * size — one real 8K context is 448 MiB, not 1.9 GB) between the two
 * Spark boxes, with the REMOTE CPU held
 * idle and verified from /proc/stat sampling during the transfer window.
 *
 * Modes:
 *   write — client RDMA-WRITEs the image into the server's exported buffer
 *   read  — server pre-fills its buffer; client RDMA-READs (pulls) it
 *   tcp   — kernel-TCP baseline moving the same payload (separate socket)
 *   --e2e (write mode only) — C5 remote-completion semantics: after each
 *     pass the client posts a sequence flag WR; the server polls its own
 *     flag word (one busy core = the notification tax) and echoes the seq
 *     over ctrl. Client times last-payload-CQE -> echo on ITS clock only
 *     (cross-box clocks are not comparable) = e2e notification latency.
 *     Server needs --passes >= client's (it polls that many flags).
 *
 * Protocol (control via bilateral 8-byte messages on the same QP):
 *   client GO  -> server snapshots /proc/stat
 *   transfer   -> server sleeps (sampling nothing; one-sided = no CPU work)
 *   client FIN -> server snapshots again, computes idle%, replies RESULT
 * >90% idle. Pattern-verified tail+head via RDMA READ fence after WRITE.
 *
 * Build (in umt/): make kv_bench    Run via bench/s6_run.sh.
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
#include <errno.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <pthread.h>
#ifdef __APPLE__
/* macOS syntax-check stub: the bench runs in the Linux container */
typedef int pthread_barrier_t;
typedef struct { int x; } pthread_barrierattr_t;
static int pthread_barrier_init(pthread_barrier_t *b, void *a, unsigned n) { (void)a; *b = (int)n; return 0; }
static int pthread_barrier_wait(pthread_barrier_t *b) { (void)b; return 0; }
static int pthread_barrier_destroy(pthread_barrier_t *b) { (void)b; return 0; }
#endif

#include "umt.h"

#define KV_TOKENS 8192
#define KV_BYTES_PER_TOKEN (225 * 1024)             /* 4× GQA size — stress image */
#define KV_TOTAL ((size_t)KV_TOKENS * KV_BYTES_PER_TOKEN)   /* ~1.9 GB */
#define DEPTH_DEFAULT 64
#define CTRL_PORT_DEFAULT 18815
#define QPS_MAX 8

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

static void fill(void *buf, size_t n)
{
    uint64_t *p = buf;
    uint64_t s = 0xfeedface12345678ULL;
    for (size_t i = 0; i < n / 8; i++) p[i] = xs64(&s);
}

static int dblcmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

/* Verify a WINDOW of n bytes at win[0..n/8) against the pattern draws that
 * correspond to absolute pattern offset pat_off. Callers pass either a
 * 16-byte RDMA-read probe (win = probe) or a window inside the full image
 * (win = img + off, pat_off = off). */
static bool verify_window(const void *win, size_t pat_off, size_t n, size_t *bad_word)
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

/* process CPU time (utime+stime, clock ticks) from /proc/self/stat —
 * B2 local-tax accounting: the busy-poll loop burns a core by design;
 * this makes the cost visible as ms/GB and core-fraction */
static int selfcpu_read(unsigned long long *ticks)
{
    FILE *f = fopen("/proc/self/stat", "r");
    if (!f) return -1;
    char buf[2048];
    if (!fgets(buf, sizeof buf, f)) { fclose(f); return -1; }
    fclose(f);
    char *p = strrchr(buf, ')');
    if (!p) return -1;
    unsigned long long ut = 0, st = 0;
    if (sscanf(p + 1, "%*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %llu %llu",
               &ut, &st) != 2) return -1;
    *ticks = ut + st;
    return 0;
}

/* control-message helpers over the bilateral path */
static int wr_all_local(int fd, const void *buf, size_t n)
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

/* Expected 16 B fence-probe windows, computed ONCE by a linear pattern walk
 * at setup. The original verify_window replayed the xorshift stream from
 * seed to each probe's offset PER PASS — O(total) CPU inside the timed
 * window — which is the entire origin of the phantom "4.3 GB/s streaming
 * ceiling" (isolated via pattern-verify ablation). */
static uint64_t exp_win[3][2];

static void precompute_expected(size_t total)
{
    uint64_t s = 0xfeedface12345678ULL;
    size_t offs[3] = { 0, total / 2, total >= 32 ? total - 16 : 0 };
    for (size_t i = 0; i < total / 8; i++) {
        uint64_t v = xs64(&s);
        for (int w = 0; w < 3; w++) {
            size_t o8 = offs[w] / 8;
            if (i == o8) exp_win[w][0] = v;
            if (i == o8 + 1) exp_win[w][1] = v;
        }
    }
}

/* A.1 multi-threaded client: one worker thread per engine (threads==qps),
 * each with its own posting/polling loop, pinned to its own core. The
 * single-core client saturated near 21 GB/s of WR posting across four
 * engines; per-engine threads remove that ceiling. Receiver side stays
 * single-threaded (measured 95% idle). */
struct thr_arg {
    umt_ep_t *ep;
    int idx, qps, depth, cpu;
    int is_write, same_addr;
    void *local;
    size_t total, chunk;
    uint64_t remote_addr;
    uint32_t rkey, lkey;
    pthread_barrier_t *bar;
    double secs;
    size_t bytes;
    int fail, posted_any;
};

static void *thr_move(void *p)
{
    struct thr_arg *a = p;
    if (a->cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(a->cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }
    size_t stripe = (size_t)a->qps * a->chunk;
    size_t rounds = (a->total + stripe - 1) / stripe;
    int in_flight = 0;
    size_t next_r = 0, posted_b = 0;
    /* fill this engine's pipeline (untimed), then a common start line */
    while (in_flight < a->depth) {
        size_t r = next_r;
        if (r >= rounds) break;
        size_t off = r * stripe + (size_t)a->idx * a->chunk;
        if (off >= a->total) break;
        size_t n = a->total - off;
        if (n > a->chunk) n = a->chunk;
        uint64_t ra = a->remote_addr + (a->same_addr ? 0 : off);
        void *la = (uint8_t *)a->local + off;
        int rc = a->is_write
            ? umt_rdma_write(a->ep, ra, a->rkey, la, n, a->lkey, 0)
            : umt_rdma_read(a->ep, la, n, a->lkey, ra, a->rkey, 0);
        if (rc) { a->fail = 1; return NULL; }
        in_flight++; next_r++; posted_b += n; a->posted_any = 1;
    }
    pthread_barrier_wait(a->bar);
    uint64_t t0 = now_ns();
    for (;;) {
        while (in_flight < a->depth && next_r < rounds) {
            size_t off = next_r * stripe + (size_t)a->idx * a->chunk;
            if (off >= a->total) { next_r = rounds; break; }
            size_t n = a->total - off;
            if (n > a->chunk) n = a->chunk;
            uint64_t ra = a->remote_addr + (a->same_addr ? 0 : off);
            void *la = (uint8_t *)a->local + off;
            int rc = a->is_write
                ? umt_rdma_write(a->ep, ra, a->rkey, la, n, a->lkey, 0)
                : umt_rdma_read(a->ep, la, n, a->lkey, ra, a->rkey, 0);
            if (rc) { a->fail = 1; return NULL; }
            in_flight++; next_r++; posted_b += n;
        }
        int reaped = umt_rdma_poll(a->ep, a->depth);
        if (reaped < 0) { a->fail = 1; return NULL; }
        in_flight -= reaped;
        if (next_r >= rounds && in_flight == 0) break;
    }
    a->secs = (double)(now_ns() - t0) / 1e9;
    a->bytes = posted_b;
    return NULL;
}

/* one-sided transfer core: stripe `chunk`-sized ops across `qps` endpoints,
 * depth-limited per endpoint, timed from full pipelines to last completion */
static int rdma_move_multi(umt_ep_t **eps, int qps, int is_write, void *local,
                           size_t total, size_t chunk, int depth,
                           uint64_t remote_addr, const uint32_t *rkeys,
                           const uint32_t *lkeys, int same_addr, double *secs,
                           int np_engines, int threads, int cpu_base)
{
    if (threads > 1) {
        if (threads != qps) {
            fprintf(stderr, "--threads>1 requires threads == qps\n");
            return -1;
        }
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, threads);
        struct thr_arg args[QPS_MAX];
        pthread_t tid[QPS_MAX];
        for (int t = 0; t < threads; t++) {
            args[t] = (struct thr_arg){
                .ep = eps[t], .idx = t, .qps = qps, .depth = depth,
                .cpu = cpu_base >= 0 ? cpu_base + t : -1,
                .is_write = is_write, .same_addr = same_addr,
                .local = local, .total = total, .chunk = chunk,
                .remote_addr = remote_addr, .rkey = rkeys[t],
                .lkey = lkeys[t], .bar = &bar,
            };
            if (pthread_create(&tid[t], NULL, thr_move, &args[t])) {
                pthread_barrier_destroy(&bar);
                return -1;
            }
        }
        double worst = 0;
        int fail = 0;
        for (int t = 0; t < threads; t++) {
            pthread_join(tid[t], NULL);
            if (args[t].fail) fail = 1;
            if (args[t].secs > worst) worst = args[t].secs;
        }
        pthread_barrier_destroy(&bar);
        if (fail) return -1;
        *secs = worst;
        goto fence;
    }
{
    size_t stripe = (size_t)qps * chunk;            /* one round across eps */
    size_t rounds = (total + stripe - 1) / stripe;
    int in_flight[QPS_MAX] = {0};
    int round_idx[QPS_MAX] = {0};                   /* next round per ep */
    uint64_t t0 = 0;
    int any_posted = 0;
    /* when the whole transfer fits in one pipeline fill, time from the first
     * completion (the "wait until all eps full" guard never triggers) */
    size_t total_chunks = 0;
    for (int e = 0; e < qps; e++) {
        size_t last = (size_t)rounds * stripe + (size_t)e * chunk;
        size_t nch = rounds;
        if (last - chunk >= total) nch = 0;         /* ep beyond data */
        total_chunks += nch;
    }
    int fill_mode = total_chunks <= (size_t)qps * depth;

    for (;;) {
        int all_done = 1;
        for (int e = 0; e < qps; e++) {
            /* fill ep e's pipeline to depth */
            while (in_flight[e] < depth && round_idx[e] < rounds) {
                size_t off = (size_t)round_idx[e] * stripe + (size_t)e * chunk;
                if (off >= total) break;
                if (same_addr) off = 0;   /* S1-style: all WRs to one address */
                size_t n = total - off;
                if (n > chunk) n = chunk;
                uint64_t ra = remote_addr + off;
                void *la = (uint8_t *)local + off;
                int rc = is_write
                    ? umt_rdma_write(eps[e], ra, rkeys[e], la, n, lkeys[e], 0)
                    : umt_rdma_read(eps[e], la, n, lkeys[e], ra, rkeys[e], 0);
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
    *secs = (double)(now_ns() - t0) / 1e9;
    }
fence:;
    /* fence: read sampled 16 B windows (head, mid, tail) and verify */
    uint8_t probe[3][16];
    umt_mr_t *tmr[8] = {0};
    /* probes must be registered on EACH engine they are posted from:
     * engines are separate devices with separate protection domains */
    for (int e = 0; e < qps; e++) {
        int pe = e % np_engines;
        if (!tmr[pe]) tmr[pe] = umt_reg_mr_on(pe, probe, sizeof probe);
        if (!tmr[pe]) return -1;
    }
    size_t offs[3] = { 0, total / 2, total >= 32 ? total - 16 : 0 };
    for (int s = 0; s < 3; s++)
        if (umt_rdma_read(eps[s % qps], probe[s], 16,
                          umt_mr_lkey(tmr[(s % qps) % np_engines]),
                          remote_addr + offs[s], rkeys[s % qps], 0)) return -1;
    for (int e = 0; e < qps; e++)
        while (umt_rdma_posted(eps[e]) > 0)
            if (umt_rdma_poll(eps[e], 8) < 0) return -1;
    bool ok = true;
    for (int s = 0; s < 3; s++)
        ok = ok && memcmp(probe[s], exp_win[s], 16) == 0;
    for (int e = 0; e < 8; e++)
        if (tmr[e]) umt_dereg_mr(tmr[e]);
    if (!ok) { fprintf(stderr, "kv: pattern verify FAILED\n"); return -1; }
    return 0;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *role = "client", *peer = NULL, *mode = "write", *ports_s = NULL;
    int cpu_pin = -1;
    int port = CTRL_PORT_DEFAULT, depth = DEPTH_DEFAULT, qps = 1, ppasses = 3;
    int same_addr = 0, e2e = 0, threads = 1;
    size_t chunk = 1024 * 1024, total = KV_TOTAL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if (!strcmp(argv[i], "--peer") && i + 1 < argc) peer = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ports") && i + 1 < argc) ports_s = argv[++i];
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--total") && i + 1 < argc) total = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--qps") && i + 1 < argc) qps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu_pin = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--passes") && i + 1 < argc) ppasses = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--same-addr")) same_addr = 1;
        else if (!strcmp(argv[i], "--e2e")) e2e = 1;
    }
    if (qps < 1 || qps > QPS_MAX) { fprintf(stderr, "--qps 1..%d\n", QPS_MAX); return 1; }
    if (ppasses < 1) ppasses = 1;
    if (ppasses > 1024) ppasses = 1024;
    if (e2e && strcmp(mode, "write")) { fprintf(stderr, "--e2e needs --mode write\n"); return 1; }
    if (cpu_pin >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_pin, &set);
        if (sched_setaffinity(0, sizeof set, &set))
            fprintf(stderr, "warn: pin cpu %d failed\n", cpu_pin);
    }
    if (umt_init(NULL, -1) != 0) { fprintf(stderr, "FAIL umt_init\n"); return 1; }

    /* tcp mode is standalone kernel-TCP, no verbs path needed */
    if (!strcmp(mode, "tcp")) {
        if (!strcmp(role, "server")) {
            int lfd = socket(AF_INET, SOCK_STREAM, 0);
            int one = 1;
            setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
            struct sockaddr_in a;
            memset(&a, 0, sizeof a);
            a.sin_family = AF_INET;
            a.sin_addr.s_addr = htonl(INADDR_ANY);
            a.sin_port = htons((uint16_t)port);
            if (bind(lfd, (struct sockaddr *)&a, sizeof a)) { perror("bind"); return 1; }
            listen(lfd, 4);
            printf("server: port %d\n", port);
            fflush(stdout);
            int c = accept(lfd, NULL, NULL);
            close(lfd);
            struct cpustat s0, s1;
            cpustat_read(&s0);
            void *buf = malloc(1 << 20);
            uint64_t got = 0;
            while (got < total) {
                ssize_t r = read(c, buf, 1 << 20);
                if (r <= 0) break;
                got += (uint64_t)r;
            }
            cpustat_read(&s1);
            close(c);
            fprintf(stdout, "{\"kind\":\"s6_point\",\"mode\":\"tcp\",\"role\":\"server\","
                            "\"bytes\":%llu,\"remote_idle_pct\":%.2f}\n",
                    (unsigned long long)got, idle_pct_between(&s0, &s1));
            return got == total ? 0 : 1;
        }
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct sockaddr_in a;
        memset(&a, 0, sizeof a);
        a.sin_family = AF_INET;
        inet_pton(AF_INET, peer, &a.sin_addr);
        a.sin_port = htons((uint16_t)port);
        if (connect(fd, (struct sockaddr *)&a, sizeof a)) { perror("connect"); return 1; }
        void *buf = malloc(16 << 20);
        fill(buf, 16 << 20);
        unsigned long long tc0 = 0;
        struct cpustat tls0, tls1;
        selfcpu_read(&tc0);
        cpustat_read(&tls0);
        uint64_t t0 = now_ns();
        uint64_t sent = 0;
        while (sent < total) {
            size_t n = total - sent;
            if (n > (16 << 20)) n = 16 << 20;
            if (wr_all_local(fd, buf, n)) return 1;
            sent += n;
        }
        double secs = (double)(now_ns() - t0) / 1e9;
        unsigned long long tc1 = 0;
        selfcpu_read(&tc1);
        cpustat_read(&tls1);
        close(fd);
        double tc_secs = (double)(tc1 - tc0) / (double)sysconf(_SC_CLK_TCK);
        double tl_idle = idle_pct_between(&tls0, &tls1);
        char ts[40];
        ts_iso(ts, sizeof ts);
        fprintf(stdout, "{\"kind\":\"s6_point\",\"ts\":\"%s\",\"mode\":\"tcp\",\"bytes\":%llu,"
                        "\"gbps\":%.3f,\"secs\":%.3f,"
                        "\"local_cpu_ms_per_gb\":%.3f,\"local_core_frac\":%.3f,"
                        "\"local_sys_busy_pct\":%.2f}\n",
                ts, (unsigned long long)sent, (double)sent / secs / 1e9, secs,
                tc_secs * 1e3 / ((double)sent / 1e9),
                secs > 0 ? tc_secs / secs : -1.0,
                tl_idle < 0 ? -1.0 : 100.0 - tl_idle);
        return 0;
    }

    /* verbs modes: payload range [0,total) + C5 flag slab at [total,+64).
     * UMT_KV_LADDER_SETUP (client, suppressor bisection): defer the img
     * malloc+reg to AFTER the ep is ready — mem_ladder's setup order. */
    int ladder_setup = getenv("UMT_KV_LADDER_SETUP") != NULL;
    int np = umt_port_count();               /* engines in the wiring table */
    if (np < 1) np = 1;
    int eng_ports[8] = {0};
    if (ports_s) {                            /* --ports p0,p1,... */
        char buf[128];
        snprintf(buf, sizeof buf, "%s", ports_s);
        char *save = NULL;
        int i = 0;
        for (char *tok = strtok_r(buf, ",", &save); tok && i < 8; tok = strtok_r(NULL, ",", &save))
            eng_ports[i++] = atoi(tok);
    }
    void *img = NULL;
    umt_mr_t *imgmr = NULL;
    umt_mr_t *eng_mr[8] = {0};               /* per-engine registration */
    if (!ladder_setup) {
        img = malloc(total + UMT_KV_FLAG_BYTES);
        if (!img) { fprintf(stderr, "FAIL malloc\n"); return 1; }
        memset((uint8_t *)img + total, 0, UMT_KV_FLAG_BYTES);
        for (int e = 0; e < np; e++) {
            eng_mr[e] = umt_reg_mr_on(e, img, total + UMT_KV_FLAG_BYTES);
            if (!eng_mr[e]) { fprintf(stderr, "FAIL reg_mr engine %d\n", e); return 1; }
        }
        imgmr = eng_mr[0];
    }
    uint8_t ctrl[16];
    umt_mr_t *cmr = umt_reg_mr(ctrl, sizeof ctrl);

    if (!strcmp(role, "server")) {
        if (!img) {                             /* ladder_setup is client-only */
            img = malloc(total + UMT_KV_FLAG_BYTES);
            if (!img) { fprintf(stderr, "FAIL malloc\n"); return 1; }
            memset((uint8_t *)img + total, 0, UMT_KV_FLAG_BYTES);
            imgmr = umt_reg_mr(img, total + UMT_KV_FLAG_BYTES);
            if (!imgmr) { fprintf(stderr, "FAIL reg_mr\n"); return 1; }
        }
        fill(img, total);                       /* the KV image lives here */
        /* one listener per engine; ep i is served by listener i%np and
         * exports THAT engine's registration (rkeys are per protection
         * domain, and engines are separate devices) */
        umt_lsn_t *lsns[8];
        for (int e = 0; e < np; e++) {
            lsns[e] = umt_listen_p(0, e);
            if (!lsns[e]) return 1;
            printf("server: port %d engine %d\n", umt_listen_port(lsns[e]), e);
        }
        fflush(stdout);
        umt_ep_t *eps[QPS_MAX];
        int nacc = 0, nready = 0;
        while (nready < qps) {
            if (nacc < qps) {
                int le = nacc % np;
                umt_ep_t *ep = umt_accept(lsns[le]);
                if (ep) {
                    if (!umt_ep_ready(ep))
                        (void)umt_ep_export(ep, eng_mr[le]);  /* engine-matched */
                    eps[nacc++] = ep;
                }
            }
            for (int e = 0; e < nacc; e++) {
                if (umt_ep_ready(eps[e])) continue;
                if (umt_ep_progress(eps[e]) != 0) return 1;
                if (umt_ep_ready(eps[e])) nready++;
            }
        }
        for (int e = 0; e < np; e++) umt_listen_close(lsns[e]);
        uint64_t cmd = 0;
        if (ctrl_recv_wait(eps[0], ctrl, cmr, &cmd)) return 1;   /* GO */
        struct cpustat s0, s1;
        cpustat_read(&s0);
        int fin_consumed = 0;
        if (e2e) {
            /* poll the flag word for seq 1..passes; the FIN irecv is
             * pre-posted as a mismatch guard (client done early => clean
             * abort instead of a hang) and consumed here */
            volatile uint64_t *flag = (volatile uint64_t *)((uint8_t *)img + total);
            umt_req_t *fin = umt_irecv(eps[0], ctrl, 8, umt_mr_lkey(cmr));
            if (!fin) return 1;
            uint64_t spins = 0;
            for (int p = 1; p <= ppasses; p++) {
                while (!umt_kv_flag_done(flag, (uint64_t)p)) {
                    spins++;
                    int done = 0;
                    if (umt_test(fin, &done, NULL) != 0) return 1;
                    if (done) {
                        fprintf(stderr, "server: FIN before flag %d (--passes mismatch?)\n", p);
                        return 1;
                    }
                }
                if (ctrl_send(eps[0], ctrl, cmr, (uint64_t)p)) return 1;
            }
            int done = 0;
            while (!done)
                if (umt_test(fin, &done, NULL) != 0) return 1;
            fin_consumed = 1;
            printf("server: e2e flags x%d, poll spins=%llu\n",
                   ppasses, (unsigned long long)spins);
        }
        if (!fin_consumed &&
            ctrl_recv_wait(eps[0], ctrl, cmr, &cmd)) return 1;   /* FIN */
        cpustat_read(&s1);
        double idle = idle_pct_between(&s0, &s1);
        if (ctrl_send(eps[0], ctrl, cmr, *(uint64_t *)&idle)) return 1;
        printf("server: done idle=%.2f%%\n", idle);
        return 0;
    }

    /* client */
    if (!peer) { fprintf(stderr, "client needs --peer\n"); return 1; }
    umt_ep_t *eps[QPS_MAX];
    uint32_t rkeys[QPS_MAX], lkeys[QPS_MAX];
    if (!ports_s) eng_ports[0] = port;
    for (int e = 0; e < qps; e++) {
        int pe = e % np;
        eps[e] = umt_connect_p(peer, eng_ports[pe], pe);
        if (!eps[e]) return 1;
    }
    for (int e = 0; e < qps; e++)
        for (;;)
            if (umt_ep_progress(eps[e]) != 0) return 1;
            else if (umt_ep_ready(eps[e])) break;
    uint64_t remote_addr = umt_ep_peer_vaddr(eps[0]);
    for (int e = 0; e < qps; e++) {
        rkeys[e] = umt_ep_peer_rkey(eps[e]);
        if (!rkeys[e]) { fprintf(stderr, "FAIL: server exported no region (rkey 0, ep %d)\n", e); return 1; }
    }
    if (!img) {                                 /* ladder setup order: alloc+reg
                                                 * after the QP is live */
        img = malloc(total + UMT_KV_FLAG_BYTES);
        if (!img) { fprintf(stderr, "FAIL malloc\n"); return 1; }
        memset((uint8_t *)img + total, 0, UMT_KV_FLAG_BYTES);
        for (int e = 0; e < np; e++) {
            eng_mr[e] = umt_reg_mr_on(e, img, total + UMT_KV_FLAG_BYTES);
            if (!eng_mr[e]) { fprintf(stderr, "FAIL reg_mr engine %d\n", e); return 1; }
        }
        imgmr = eng_mr[0];
    }
    for (int e = 0; e < qps; e++) lkeys[e] = umt_mr_lkey(eng_mr[e % np]);

    int is_write = !strcmp(mode, "write");
    if (is_write) fill(img, total);             /* push: fill locally */
    precompute_expected(total);                 /* O(1) fence verify after this */

    /* B2 local CPU accounting window: GO .. end of passes */
    unsigned long long b2_cpu0 = 0;
    struct cpustat b2_ls0, b2_ls1;
    uint64_t b2_wall0 = now_ns();
    selfcpu_read(&b2_cpu0);
    cpustat_read(&b2_ls0);
    if (ctrl_send(eps[0], ctrl, cmr, 1)) return 1;  /* GO */
    double secs = 0, secs_first = 0;
    int passes = ppasses;
    double notify_us[1024] = {0}, notify_mean = 0, notify_max = 0;
    double notify_p50 = 0, notify_p99 = 0, notify_p999 = 0;
    for (int p = 0; p < passes; p++) {
        double s = 0;
        if (rdma_move_multi(eps, qps, is_write, img, total, chunk, depth,
                            remote_addr, rkeys, lkeys, same_addr, &s, np,
                            threads, cpu_pin)) {
            fprintf(stderr, "FAIL: rdma_move %s (pass %d)\n", mode, p);
            return 1;
        }
        if (p == 0) secs_first = s;
        secs += s;
        if (e2e) {
            /* t_cqe is after rdma_move_multi's fence+verify, so the window
             * below is the pure notification path, all on this clock:
             * flag post -> wire -> server poll -> ctrl echo -> here */
            uint64_t t_cqe = now_ns();
            if (umt_kv_flag_post(eps[0], remote_addr + total, rkeys[0],
                                 (uint64_t)(p + 1))) {
                fprintf(stderr, "FAIL: flag post (pass %d)\n", p);
                return 1;
            }
            while (umt_rdma_posted(eps[0]) > 0)
                if (umt_rdma_poll(eps[0], depth) < 0) return 1;
            uint64_t echo = 0;
            if (ctrl_recv_wait(eps[0], ctrl, cmr, &echo)) return 1;
            if (echo != (uint64_t)(p + 1)) {
                fprintf(stderr, "FAIL: e2e echo %llu != %d\n",
                        (unsigned long long)echo, p + 1);
                return 1;
            }
            notify_us[p] = (double)(now_ns() - t_cqe) / 1e3;
            if (notify_us[p] > notify_max) notify_max = notify_us[p];
        }
    }
    secs /= passes;   /* mean per-pass; secs_first kept for ramp diagnostics */
    if (e2e) {
        double sum = 0;
        for (int p = 0; p < passes; p++) sum += notify_us[p];
        notify_mean = sum / passes;
        qsort(notify_us, (size_t)passes, sizeof *notify_us, dblcmp);
        notify_p50 = notify_us[(size_t)((passes - 1) * 0.50)];
        notify_p99 = notify_us[(size_t)((passes - 1) * 0.99)];
        notify_p999 = notify_us[(size_t)((passes - 1) * 0.999)];
    }
    if (!is_write) {                             /* pull: verify local copy */
        /* diagnostic: if data lands after a delay, the transfer loop exited
         * while READs were still in flight (completion-accounting race) */
        if (getenv("UMT_KV_SLEEP")) {
            int ms = atoi(getenv("UMT_KV_SLEEP"));
            fprintf(stderr, "diag: sleeping %d ms before verify\n", ms);
            usleep(ms * 1000);
        }
        /* coarse full scan: check the first 4 KB of every 1 MB segment.
         * Single linear pattern walk (the naive per-window skip loop made
         * this O(total^2/chunk) — hundreds of seconds at 1.9 GB) */
        int badsegs = 0;
        size_t first_bad = (size_t)-1;
        {
            const uint64_t *p = img;
            size_t words = total / 8;
            const size_t WSEG = (1024 * 1024) / 8;   /* words per segment */
            const size_t WCHECK = 4096 / 8;          /* words checked */
            uint64_t s = 0xfeedface12345678ULL;
            int seg_bad = 0;
            for (size_t w = 0; w < words; w++) {
                uint64_t want = xs64(&s);
                size_t k = w % WSEG;
                if (k < WCHECK) {
                    if (p[w] != want) {
                        seg_bad = 1;
                        if (first_bad == (size_t)-1) first_bad = w * 8;
                    }
                }
                if (k == WSEG - 1) {
                    if (seg_bad) badsegs++;
                    seg_bad = 0;
                }
            }
            if (seg_bad) badsegs++;
        }
        if (badsegs) {
            uint64_t got = *(const uint64_t *)((const uint8_t *)img + first_bad);
            uint64_t s = 0xfeedface12345678ULL;
            uint64_t want = 0;
            for (size_t i = 0; i <= first_bad / 8; i++) want = xs64(&s);
            fprintf(stderr, "FAIL: read-back verify: %d bad 1MB-segments, first at off=%zu "
                            "(0x%zx): got=%llx want=%llx\n",
                    badsegs, first_bad, first_bad,
                    (unsigned long long)got, (unsigned long long)want);
            return 1;
        }
    }
    /* B2: close the local CPU window */
    uint64_t b2_wall1 = now_ns();
    unsigned long long b2_cpu1 = 0;
    selfcpu_read(&b2_cpu1);
    cpustat_read(&b2_ls1);
    double b2_cpu_secs = (double)(b2_cpu1 - b2_cpu0) / (double)sysconf(_SC_CLK_TCK);
    double b2_wall_secs = (double)(b2_wall1 - b2_wall0) / 1e9;
    double b2_bytes = (double)total * (double)passes;
    double b2_ms_per_gb = b2_cpu_secs * 1e3 / (b2_bytes / 1e9);
    double b2_core_frac = b2_wall_secs > 0 ? b2_cpu_secs / b2_wall_secs : -1;
    double b2_local_idle = idle_pct_between(&b2_ls0, &b2_ls1);
    if (ctrl_send(eps[0], ctrl, cmr, 2)) return 1;  /* FIN */
    uint64_t idleq = 0;
    if (ctrl_recv_wait(eps[0], ctrl, cmr, &idleq)) return 1;
    double idle;
    memcpy(&idle, &idleq, 8);

    char ts[40];
    ts_iso(ts, sizeof ts);
    double gbps = (double)total / secs / 1e9;
    double gbps_first = (double)total / secs_first / 1e9;
    fprintf(stdout, "{\"kind\":\"s6_point\",\"ts\":\"%s\",\"mode\":\"%s\",\"bytes\":%llu,"
                    "\"chunk\":%zu,\"depth\":%d,\"qps\":%d,\"engines\":%d,\"threads\":%d,\"passes\":%d,"
                    "\"gbps\":%.3f,\"gbps_first_pass\":%.3f,\"secs\":%.3f,"
                    "\"remote_idle_pct\":%.2f,\"e2e\":%d,"
                    "\"e2e_notify_us_mean\":%.2f,\"e2e_notify_us_max\":%.2f,"
                    "\"e2e_notify_us_p50\":%.2f,\"e2e_notify_us_p99\":%.2f,"
                    "\"e2e_notify_us_p999\":%.2f,"
                    "\"local_cpu_ms_per_gb\":%.3f,\"local_core_frac\":%.3f,"
                    "\"local_sys_busy_pct\":%.2f}\n",
            ts, mode, (unsigned long long)total, chunk, depth, qps, np, threads, passes,
            gbps, gbps_first, secs, idle, e2e, notify_mean, notify_max,
            notify_p50, notify_p99, notify_p999, b2_ms_per_gb, b2_core_frac,
            b2_local_idle < 0 ? -1.0 : 100.0 - b2_local_idle);
    fprintf(stderr, "kv %s qps=%d: %.3f GB/s (first pass %.3f), remote idle %.2f%%\n",
            mode, qps, gbps, gbps_first, idle);
    if (e2e)
        fprintf(stderr, "kv e2e notify: mean %.2f p50 %.2f p99 %.2f p999 %.2f max %.2f us "
                        "over %d passes\n",
                notify_mean, notify_p50, notify_p99, notify_p999, notify_max, passes);
    return 0;
}
