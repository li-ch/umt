/*
 * alloc_matrix.cu — Rev2 stage-1 E0/E1 allocation-accessibility microbench.
 *
 * E0 matrix (roles server=sp2 / client=sp1, like bench/kv_bench.c): for each
 * allocation mode
 *   device   cudaMalloc
 *   managed  cudaMallocManaged
 *   pinned   cudaHostAlloc
 *   hostreg  malloc + ibv_reg_mr
 * the server allocates the buffer (--total, default 512 MiB, + 64 B kv flag
 * slab), attempts per-engine NIC registration on the SAME pointer (m4),
 * runs the local accessibility measurements on it (m1 GPU grid-stride
 * copy kernel r+w, m2 cudaMemcpy h2d/d2h with per-mode operand semantics,
 * m3 CPU memcpy) and exports the region through the umt handshake when
 * registration succeeded. The client relays m1..m4 to JSONL (one line per
 * measurement), then measures:
 *   m5  RDMA-WRITE push striped over 2 eps across BOTH engines into the
 *       registered buffer (umt_connect_p + per-engine umt_reg_mr_on keys,
 *       exactly the kv_bench pattern), pattern-fenced head/mid/tail each rep;
 *   m6  (hostreg only) concurrency probe: the server's GPU kernel writes
 *       pattern A into the first half while the client NIC-writes pattern B
 *       into the disjoint second half; both halves verified afterwards
 *       (gpu half vs cpu-generated pattern, also via a cudaMemcpy probe;
 *       nic half vs the client pattern) -> concurrent_ok.
 * E1 (role gpuloop, sp1): the m1 kernel in a loop over a device buffer,
 * one JSONL line per 2 s window — the GPU-load leg of the interference
 * measurement (paired with kv_bench pushes).
 *
 * Scars honored (this codebase): wr_id 0 for one-sided ops — never invent
 * wr_id schemes (ring-slot markers collide with ARM64 heap pointers);
 * register every buffer on the engine it is posted from (cross-PD keys are
 * silent EINVAL); flag slab appended after the payload range (kv
 * convention); cudaMemcpy on unified memory may short-circuit — recorded,
 * not assumed.
 *
 * Pre-registered in docs/away-20261110/prompts/P5-boxes-stage1.md; frozen
 * readouts E0-REG-DEVICE / E0-GPUHOST / E0-CONCURRENT / E1-INTERFERE.
 *
 * Build (runner layout, in umt/): make alloc_matrix    (nvcc, pytorch:25.09)
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <sched.h>
#include <cuda_runtime.h>

#include "umt.h"

#define AM_CTRL_PORT_DEFAULT 18821
#define AM_QPS_MAX 8
#define AM_ENG_MAX 8
#define AM_FLAG_BYTES UMT_KV_FLAG_BYTES
#define AM_SEED_W 0x57ULL                 /* warm/fill pattern */
#define AM_SEED_A 0xA5A5A5A5A5A5A5A5ULL   /* m6 gpu half */
#define AM_SEED_B 0x5B5B5B5B5B5B5B5BULL   /* m6 nic half */
#define AM_CTRL_BYTES 4096

/* ------------------------------------------------------------- helpers */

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

/* kv_bench's xorshift image pattern (m5 payload) */
static uint64_t xs64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x * 11400714819323198485ULL;
}

static void kvfill(void *buf, size_t n)
{
    uint64_t *p = (uint64_t *)buf;
    uint64_t s = 0xfeedface12345678ULL;
    for (size_t i = 0; i < n / 8; i++) p[i] = xs64(&s);
}

/* position-dependent 64-bit pattern, identical on host and device
 * (m6 halves). pat(i) = splitmix-style finalizer of (i ^ seed*prime). */
static uint64_t h_pat(uint64_t i, uint64_t seed)
{
    uint64_t x = i ^ (seed * 0x100000001B3ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* make error strings JSON-safe (quotes/backslash/control -> space) */
static void json_sanitize(char *s)
{
    for (char *p = s; *p; p++)
        if (*p == '"' || *p == '\\' || (unsigned char)*p < 0x20) *p = ' ';
}

__device__ __forceinline__ unsigned long long d_pat(unsigned long long i,
                                                    unsigned long long seed)
{
    unsigned long long x = i ^ (seed * 0x100000001B3ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__global__ void k_fill(unsigned long long *buf, unsigned long long nwords,
                       unsigned long long seed)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < nwords; i += stride) buf[i] = d_pat(i, seed);
}

/* grid-stride copy: reads src[0..nwords), writes dst[0..nwords) */
__global__ void k_copy(unsigned long long *dst, const unsigned long long *src,
                       unsigned long long nwords)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < nwords; i += stride) dst[i] = src[i];
}

static void cuda_errs(char *dst, size_t cap, cudaError_t e, const char *what)
{
    snprintf(dst, cap, "%s: %s", what, cudaGetErrorString(e));
    json_sanitize(dst);
}

/* ------------------------------------------------- server->client payload */

struct am_result {
    char     ts[40];                 /* server UTC of the m1..m4 batch */
    double   gpu_rw_gbps;            /* m1 mean; -1 err; -2 probe too slow */
    double   gpu_probe_gbps;         /* m1 8 MiB probe rep */
    double   gpu_reps[8];
    int      gpu_n;
    int      gpu_ok;
    char     gpu_err[128];
    double   h2d_gbps, d2h_gbps;     /* m2; -1 n/a */
    char     h2d_err[64];
    char     d2h_err[64];
    double   cpu_memcpy_gbps;        /* m3; -1 n/a (device mode) */
    int      reg_ok[AM_ENG_MAX];     /* m4 per engine */
    int      reg_errno[AM_ENG_MAX];
    int      neng;
    unsigned long long total;
};

struct am_m6res {
    int concurrent_ok, a_ok, b_ok, memcpy_probe_ok;
    unsigned kernel_iters;
    double overlap_secs;
    char reason[80];
};

/* ------------------------------------------------------------- ctrl path */

/* bilateral byte messages over ep (ring); the ctrl buffer is registered on
 * engine 0 and eps[0] always binds engine 0 (same layout as kv_bench) */
static int ctrl_send_buf(umt_ep_t *ep, void *buf, umt_mr_t *mr, size_t n)
{
    umt_req_t *r = umt_isend(ep, buf, n, umt_mr_lkey(mr));
    if (!r) return -1;
    int done = 0;
    uint64_t t0 = now_ns();
    while (!done) {
        if (umt_test(r, &done, NULL) != 0) return -1;
        if (now_ns() - t0 > 180ULL * 1000000000ULL) return -2;
    }
    return 0;
}

static int ctrl_recv_buf(umt_ep_t *ep, void *buf, umt_mr_t *mr, size_t n)
{
    umt_req_t *r = umt_irecv(ep, buf, n, umt_mr_lkey(mr));
    if (!r) return -1;
    int done = 0;
    size_t sz = 0;
    uint64_t t0 = now_ns();
    while (!done) {
        if (umt_test(r, &done, &sz) != 0) return -1;
        if (now_ns() - t0 > 180ULL * 1000000000ULL) return -2;
    }
    return sz == n ? 0 : -1;
}

/* --------------------------------------------- one-sided striped mover
 * (kv_bench's rdma_move_multi, write-only, expected windows supplied by the
 * caller: m5 uses the kv image pattern, m6 half-B uses d_pat/h_pat) */
static int rdma_write_striped(umt_ep_t **eps, int qps, void *local,
                              size_t total, size_t chunk, int depth,
                              uint64_t remote_addr, const uint32_t *rkeys,
                              const uint32_t *lkeys, int np_engines,
                              const uint8_t exp[3][16], double *secs)
{
    size_t stripe = (size_t)qps * chunk;
    size_t rounds = (total + stripe - 1) / stripe;
    int in_flight[AM_QPS_MAX] = {0};
    int round_idx[AM_QPS_MAX] = {0};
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

    for (;;) {
        int all_done = 1;
        for (int e = 0; e < qps; e++) {
            while (in_flight[e] < depth && round_idx[e] < rounds) {
                size_t off = (size_t)round_idx[e] * stripe + (size_t)e * chunk;
                if (off >= total) break;
                size_t nn = total - off;
                if (nn > chunk) nn = chunk;
                if (umt_rdma_write(eps[e], remote_addr + off, rkeys[e],
                                   (uint8_t *)local + off, nn, lkeys[e], 0))
                    return -1;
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
    /* fence: RDMA-read probe head/mid/tail, registered per engine posted */
    uint8_t probe[3][16];
    umt_mr_t *tmr[AM_ENG_MAX] = {0};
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
        ok = ok && memcmp(probe[s], exp[s], 16) == 0;
    for (int e = 0; e < AM_ENG_MAX; e++)
        if (tmr[e]) umt_dereg_mr(tmr[e]);
    if (!ok) { fprintf(stderr, "am: pattern verify FAILED\n"); return -2; }
    *secs = (double)(now_ns() - t0) / 1e9;
    return 0;
}

/* expected probe windows for the kv image pattern over [0,total) */
static void exp_windows_kv(size_t total, uint8_t exp[3][16])
{
    uint64_t s = 0xfeedface12345678ULL;
    size_t offs[3] = { 0, total / 2, total >= 32 ? total - 16 : 0 };
    for (size_t i = 0; i < total / 8; i++) {
        uint64_t v = xs64(&s);
        for (int w = 0; w < 3; w++) {
            size_t o8 = offs[w] / 8;
            if (i == o8) memcpy(exp[w], &v, 8);
            if (i == o8 + 1) memcpy((uint8_t *)exp[w] + 8, &v, 8);
        }
    }
}

/* expected probe windows for h_pat with LOCAL word index over [0,nbytes)
 * (both the client fill and the server verify use the local index) */
static void exp_windows_pat(size_t nbytes, uint64_t seed, uint8_t exp[3][16])
{
    size_t offs[3] = { 0, nbytes / 2, nbytes >= 32 ? nbytes - 16 : 0 };
    for (int w = 0; w < 3; w++) {
        uint64_t v0 = h_pat(offs[w] / 8, seed);
        uint64_t v1 = h_pat(offs[w] / 8 + 1, seed);
        memcpy(exp[w], &v0, 8);
        memcpy((uint8_t *)exp[w] + 8, &v1, 8);
    }
}

/* =================================================================== */

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *role = "client", *peer = NULL, *alloc = "hostreg", *ports_s = NULL;
    int cpu_pin = -1, qps = 2, depth = 64, reps = 3, passes = 8, seconds = 30;
    size_t chunk = 1024 * 1024;
    size_t total = 512ULL << 20;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if (!strcmp(argv[i], "--alloc") && i + 1 < argc) alloc = argv[++i];
        else if (!strcmp(argv[i], "--peer") && i + 1 < argc) peer = argv[++i];
        else if (!strcmp(argv[i], "--ports") && i + 1 < argc) ports_s = argv[++i];
        else if (!strcmp(argv[i], "--total") && i + 1 < argc) total = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--qps") && i + 1 < argc) qps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu_pin = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (strcmp(alloc, "device") && strcmp(alloc, "managed") &&
        strcmp(alloc, "pinned") && strcmp(alloc, "hostreg")) {
        fprintf(stderr, "--alloc device|managed|pinned|hostreg\n"); return 1;
    }
    if (qps < 1 || qps > AM_QPS_MAX) { fprintf(stderr, "--qps 1..%d\n", AM_QPS_MAX); return 1; }
    if (cpu_pin >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_pin, &set);
        if (sched_setaffinity(0, sizeof set, &set))
            fprintf(stderr, "warn: pin cpu %d failed\n", cpu_pin);
    }

    /* ---------------- gpuloop role (E1 GPU-load leg; no verbs needed) --- */
    if (!strcmp(role, "gpuloop")) {
        unsigned long long *buf = NULL;
        cudaError_t ce = cudaMalloc((void **)&buf, total);
        if (ce != cudaSuccess) { fprintf(stderr, "FAIL cudaMalloc: %s\n", cudaGetErrorString(ce)); return 1; }
        int sm = 8;
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
        int blocks = sm * 32; if (blocks < 64) blocks = 64; if (blocks > 4096) blocks = 4096;
        unsigned long long nw = (unsigned long long)total / 8;
        k_fill<<<blocks, 256>>>(buf, nw, AM_SEED_W);
        k_copy<<<blocks, 256>>>(buf + nw / 2, buf, nw / 2);
        ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) { fprintf(stderr, "FAIL warmup: %s\n", cudaGetErrorString(ce)); return 1; }
        int win = 0;
        unsigned long long bytes = 0;
        uint64_t t0 = now_ns();
        for (;;) {
            k_copy<<<blocks, 256>>>(buf + nw / 2, buf, nw / 2);
            bytes += (unsigned long long)total;      /* r+w counted */
            uint64_t now = now_ns();
            if (now - t0 >= 2000000000ULL) {
                ce = cudaDeviceSynchronize();
                uint64_t t1 = now_ns();
                if (ce != cudaSuccess) { fprintf(stderr, "FAIL win %d: %s\n", win, cudaGetErrorString(ce)); return 1; }
                double secs = (double)(t1 - t0) / 1e9;
                char ts[40]; ts_iso(ts, sizeof ts);
                printf("{\"kind\":\"gpuloop_win\",\"ts\":\"%s\",\"win\":%d,"
                       "\"gbps\":%.3f,\"secs\":%.3f,\"rw_bytes\":%llu}\n",
                       ts, win, (double)bytes / secs / 1e9, secs, bytes);
                win++;
                bytes = 0;
                t0 = now_ns();
                if (win * 2 >= seconds) break;
            }
        }
        return 0;
    }

    if (umt_init(NULL, -1) != 0) { fprintf(stderr, "FAIL umt_init\n"); return 1; }
    int np = umt_port_count();
    if (np < 1) np = 1;
    int eng_ports[AM_ENG_MAX] = {0};
    if (ports_s) {
        char buf[128];
        snprintf(buf, sizeof buf, "%s", ports_s);
        char *save = NULL;
        int i = 0;
        for (char *tok = strtok_r(buf, ",", &save); tok && i < AM_ENG_MAX;
             tok = strtok_r(NULL, ",", &save))
            eng_ports[i++] = atoi(tok);
    }
    if (total < (2ULL << 20)) { fprintf(stderr, "--total too small\n"); return 1; }
    size_t half = total / 2;

    uint8_t ctrl[AM_CTRL_BYTES];
    memset(ctrl, 0, sizeof ctrl);
    umt_mr_t *cmr = umt_reg_mr_on(0, ctrl, sizeof ctrl);   /* eps[0] = engine 0 */
    if (!cmr) { fprintf(stderr, "FAIL reg ctrl\n"); return 1; }

    /* ================= server (sp2): alloc + m4 + m1..m3 + export ==== */
    if (!strcmp(role, "server")) {
        struct am_result R;
        memset(&R, 0, sizeof R);
        ts_iso(R.ts, sizeof R.ts);
        R.total = (unsigned long long)total;
        R.neng = np;
        R.gpu_rw_gbps = -1; R.gpu_probe_gbps = -1;
        R.h2d_gbps = -1; R.d2h_gbps = -1; R.cpu_memcpy_gbps = -1;

        void *buf = NULL;
        cudaError_t ce = cudaSuccess;
        if (!strcmp(alloc, "device"))
            ce = cudaMalloc(&buf, total + AM_FLAG_BYTES);
        else if (!strcmp(alloc, "managed"))
            ce = cudaMallocManaged(&buf, total + AM_FLAG_BYTES, cudaMemAttachGlobal);
        else if (!strcmp(alloc, "pinned"))
            ce = cudaHostAlloc(&buf, total + AM_FLAG_BYTES, cudaHostAllocDefault);
        else {
            if (posix_memalign(&buf, 4096, total + AM_FLAG_BYTES)) ce = cudaErrorMemoryAllocation;
            else memset(buf, 0, total + AM_FLAG_BYTES);
        }
        if (ce != cudaSuccess || !buf) {
            fprintf(stderr, "FAIL alloc %s: %s\n", alloc, cudaGetErrorString(ce));
            return 1;
        }
        printf("server: alloc %s total %zu ok\n", alloc, total);

        /* m4: NIC registration attempt on the SAME pointer, per engine */
        umt_mr_t *eng_mr[AM_ENG_MAX] = {0};
        for (int e = 0; e < np; e++) {
            errno = 0;
            eng_mr[e] = umt_reg_mr_on(e, buf, total + AM_FLAG_BYTES);
            R.reg_ok[e] = eng_mr[e] ? 1 : 0;
            R.reg_errno[e] = eng_mr[e] ? 0 : errno;
            printf("server: m4 reg engine %d ok=%d errno=%d (%s)\n",
                   e, R.reg_ok[e], R.reg_errno[e],
                   eng_mr[e] ? "registered" : strerror(R.reg_errno[e]));
        }

        /* m2: cudaMemcpy, per-mode operand semantics (record what happens) */
        void *hstage = malloc(total);
        void *dstage = NULL;
        if (!strcmp(alloc, "pinned") || !strcmp(alloc, "hostreg"))
            cudaMalloc(&dstage, total);
        double h2d_s = 0, d2h_s = 0;
        int h2d_ok = 1, d2h_ok = 1;
        for (int rep = 0; rep < reps; rep++) {
            uint64_t t0; cudaError_t e1, e2;
            if (!strcmp(alloc, "device") || !strcmp(alloc, "managed")) {
                t0 = now_ns();
                e1 = cudaMemcpy(buf, hstage, total, cudaMemcpyHostToDevice);
                h2d_s += (double)(now_ns() - t0) / 1e9;
                t0 = now_ns();
                e2 = cudaMemcpy(hstage, buf, total, cudaMemcpyDeviceToHost);
                d2h_s += (double)(now_ns() - t0) / 1e9;
            } else {
                t0 = now_ns();
                e1 = cudaMemcpy(dstage, buf, total, cudaMemcpyHostToDevice);
                h2d_s += (double)(now_ns() - t0) / 1e9;
                t0 = now_ns();
                e2 = cudaMemcpy(buf, dstage, total, cudaMemcpyDeviceToHost);
                d2h_s += (double)(now_ns() - t0) / 1e9;
            }
            if (e1 != cudaSuccess && h2d_ok) { h2d_ok = 0; cuda_errs(R.h2d_err, sizeof R.h2d_err, e1, "cudaMemcpy h2d"); }
            if (e2 != cudaSuccess && d2h_ok) { d2h_ok = 0; cuda_errs(R.d2h_err, sizeof R.d2h_err, e2, "cudaMemcpy d2h"); }
        }
        if (h2d_ok) R.h2d_gbps = (double)total * reps / h2d_s / 1e9;
        if (d2h_ok) R.d2h_gbps = (double)total * reps / d2h_s / 1e9;
        printf("server: m2 h2d %.3f GB/s d2h %.3f GB/s\n", R.h2d_gbps, R.d2h_gbps);

        /* m3: CPU memcpy (host-accessible modes only) */
        if (strcmp(alloc, "device")) {
            memcpy(hstage, buf, total);                  /* warm / first touch */
            uint64_t t0 = now_ns();
            for (int rep = 0; rep < reps; rep++) memcpy(hstage, buf, total);
            double s = (double)(now_ns() - t0) / 1e9;
            R.cpu_memcpy_gbps = (double)total * reps / s / 1e9;
            printf("server: m3 cpu memcpy %.3f GB/s\n", R.cpu_memcpy_gbps);
        }

        /* m1: GPU grid-stride copy kernel over the buffer (read+write),
         * small probe first (pageable-host access may be fault-driven) */
        int sm = 8;
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
        int blocks = sm * 32; if (blocks < 64) blocks = 64; if (blocks > 4096) blocks = 4096;
        unsigned long long nw = (unsigned long long)total / 8;
        unsigned long long hw = (unsigned long long)half / 8;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        int ctx_ok = 1;
        ce = cudaSuccess;
        k_fill<<<blocks, 256>>>((unsigned long long *)buf, nw, AM_SEED_W);
        ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            ctx_ok = 0; R.gpu_ok = 0;
            cuda_errs(R.gpu_err, sizeof R.gpu_err, ce, "m1 warm fill");
        }
        if (ctx_ok) {
            const size_t PB = 8ULL << 20;              /* probe: 8 MiB r + 8 MiB w */
            cudaEventRecord(ev0);
            k_copy<<<blocks, 256>>>((unsigned long long *)((uint8_t *)buf + PB),
                                    (const unsigned long long *)buf, PB / 8);
            cudaEventRecord(ev1);
            ce = cudaEventSynchronize(ev1);
            if (ce != cudaSuccess) {
                ctx_ok = 0; R.gpu_ok = 0;
                cuda_errs(R.gpu_err, sizeof R.gpu_err, ce, "m1 probe");
            } else {
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                R.gpu_probe_gbps = (double)(2 * PB) / ((double)ms / 1e3) / 1e9;
                printf("server: m1 probe %.3f GB/s\n", R.gpu_probe_gbps);
            }
        }
        if (ctx_ok && R.gpu_probe_gbps < 0.05) {
            R.gpu_rw_gbps = -2;                        /* accessible but too slow to time full */
            snprintf(R.gpu_err, sizeof R.gpu_err, "probe %.4f GB/s below 0.05 threshold", R.gpu_probe_gbps);
        } else if (ctx_ok) {
            k_copy<<<blocks, 256>>>((unsigned long long *)((uint8_t *)buf + half),
                                    (const unsigned long long *)buf, hw);
            ce = cudaDeviceSynchronize();              /* warmup */
            if (ce != cudaSuccess) {
                ctx_ok = 0; R.gpu_ok = 0;
                cuda_errs(R.gpu_err, sizeof R.gpu_err, ce, "m1 warmup copy");
            }
        }
        if (ctx_ok) {
            R.gpu_ok = 1;
            for (int rep = 0; rep < reps && rep < 8; rep++) {
                cudaEventRecord(ev0);
                k_copy<<<blocks, 256>>>((unsigned long long *)((uint8_t *)buf + half),
                                        (const unsigned long long *)buf, hw);
                cudaEventRecord(ev1);
                ce = cudaEventSynchronize(ev1);
                if (ce != cudaSuccess) {
                    R.gpu_ok = 0; R.gpu_n = rep;
                    cuda_errs(R.gpu_err, sizeof R.gpu_err, ce, "m1 timed rep");
                    break;
                }
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                R.gpu_reps[rep] = (double)total / ((double)ms / 1e3) / 1e9; /* r+w bytes = total */
                R.gpu_n = rep + 1;
            }
            if (R.gpu_ok && R.gpu_n > 0) {
                double sum = 0;
                for (int i = 0; i < R.gpu_n; i++) sum += R.gpu_reps[i];
                R.gpu_rw_gbps = sum / R.gpu_n;
            } else if (R.gpu_ok) R.gpu_rw_gbps = -1;
            printf("server: m1 gpu rw %.3f GB/s (ok=%d)\n", R.gpu_rw_gbps, R.gpu_ok);
        }
        ts_iso(R.ts, sizeof R.ts);

        /* listeners per engine; engine-matched export (kv_bench pattern) */
        umt_lsn_t *lsns[AM_ENG_MAX];
        for (int e = 0; e < np; e++) {
            lsns[e] = umt_listen_p(0, e);
            if (!lsns[e]) return 1;
            printf("server: port %d engine %d\n", umt_listen_port(lsns[e]), e);
        }
        fflush(stdout);
        umt_ep_t *eps[AM_QPS_MAX];
        int nacc = 0, nready = 0;
        while (nready < qps) {
            if (nacc < qps) {
                int le = nacc % np;
                umt_ep_t *ep = umt_accept(lsns[le]);
                if (ep) {
                    if (!umt_ep_ready(ep) && eng_mr[le])
                        (void)umt_ep_export(ep, eng_mr[le]);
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
        printf("server: connected eps=%d\n", qps);

        memcpy(ctrl, &R, sizeof R);
        if (ctrl_send_buf(eps[0], ctrl, cmr, sizeof R)) { fprintf(stderr, "FAIL send result\n"); return 1; }

        /* command loop: 2 = m6 request, 3 = FIN */
        for (;;) {
            uint64_t cmd = 0;
            if (ctrl_recv_buf(eps[0], ctrl, cmr, 8)) { fprintf(stderr, "FAIL recv cmd\n"); return 1; }
            memcpy(&cmd, ctrl, 8);
            if (cmd == 3) break;
            if (cmd != 2) { fprintf(stderr, "server: unknown cmd %llu\n", (unsigned long long)cmd); return 1; }

            struct am_m6res m6;
            memset(&m6, 0, sizeof m6);
            if (!R.gpu_ok || !ctx_ok) {
                snprintf(m6.reason, sizeof m6.reason, "gpu ctx unusable (m1: %s)", R.gpu_err);
                uint64_t ngo = 6;                       /* m6 denied: res follows */
                memcpy(ctrl, &ngo, 8);
                if (ctrl_send_buf(eps[0], ctrl, cmr, 8)) return 1;
                memcpy(ctrl, &m6, sizeof m6);
                if (ctrl_send_buf(eps[0], ctrl, cmr, sizeof m6)) return 1;
                break;                                  /* m6 is terminal */
            }
            volatile uint64_t *flag = (volatile uint64_t *)((uint8_t *)buf + total);
            uint64_t t0 = now_ns();
            unsigned iters = 0;
            k_fill<<<blocks, 256>>>((unsigned long long *)buf, hw, AM_SEED_A);
            iters++;
            uint64_t go = 5;                            /* M6GO after first launch */
            memcpy(ctrl, &go, 8);
            if (ctrl_send_buf(eps[0], ctrl, cmr, 8)) return 1;
            while (!umt_kv_flag_done(flag, 1)) {
                k_fill<<<blocks, 256>>>((unsigned long long *)buf, hw, AM_SEED_A);
                iters++;
                cudaError_t ke = cudaGetLastError();
                if (ke != cudaSuccess) { snprintf(m6.reason, sizeof m6.reason, "kernel launch: %s", cudaGetErrorString(ke)); break; }
                if (now_ns() - t0 > 15ULL * 1000000000ULL) {
                    snprintf(m6.reason, sizeof m6.reason, "flag timeout after 15 s (iters=%u)", iters);
                    break;
                }
            }
            ce = cudaDeviceSynchronize();
            double overlap = (double)(now_ns() - t0) / 1e9;
            if (ce != cudaSuccess) {
                snprintf(m6.reason, sizeof m6.reason, "final sync: %s", cudaGetErrorString(ce));
                memcpy(ctrl, &m6, sizeof m6);
                if (ctrl_send_buf(eps[0], ctrl, cmr, sizeof m6)) return 1;
                break;                                  /* m6 is terminal */
            }
            /* verify gpu half (direct + cudaMemcpy probe), then nic half */
            const uint64_t *A = (const uint64_t *)buf;
            const uint64_t *B = (const uint64_t *)((uint8_t *)buf + half);
            m6.a_ok = 1; m6.b_ok = 1;
            unsigned long long abad = 0, bbad = 0;
            for (size_t i = 0; i < hw; i++) if (A[i] != h_pat((uint64_t)i, AM_SEED_A)) abad++;
            void *tmp = malloc(half);
            cudaError_t pe = cudaMemcpy(tmp, buf, half, cudaMemcpyDeviceToHost);
            m6.memcpy_probe_ok = (pe == cudaSuccess);
            if (pe == cudaSuccess) {
                const uint64_t *T = (const uint64_t *)tmp;
                for (size_t i = 0; i < hw; i++) if (T[i] != h_pat((uint64_t)i, AM_SEED_A)) { abad++; break; }
            }
            for (size_t i = 0; i < hw; i++) if (B[i] != h_pat((uint64_t)i, AM_SEED_B)) bbad++;
            free(tmp);
            if (abad) m6.a_ok = 0;
            if (bbad) m6.b_ok = 0;
            m6.kernel_iters = iters;
            m6.overlap_secs = overlap;
            m6.concurrent_ok = m6.a_ok && m6.b_ok && umt_kv_flag_done(flag, 1);
            if (!m6.concurrent_ok && !m6.reason[0])
                snprintf(m6.reason, sizeof m6.reason, "abad=%llu bbad=%llu", abad, bbad);
            json_sanitize(m6.reason);
            printf("server: m6 concurrent_ok=%d a_ok=%d b_ok=%d iters=%u overlap=%.3fs (%s)\n",
                   m6.concurrent_ok, m6.a_ok, m6.b_ok, iters, overlap, m6.reason);
            memcpy(ctrl, &m6, sizeof m6);
            if (ctrl_send_buf(eps[0], ctrl, cmr, sizeof m6)) return 1;
            break;                                      /* m6 is terminal — no FIN round-trip
                                                         * (both-sides-sending ctrl deadlocks on
                                                         * un-posted recvs / RNR retry) */
        }
        printf("server: done\n");
        return 0;
    }

    /* ================= client (sp1): relay + m5 + m6 push ============== */
    if (!peer) { fprintf(stderr, "client needs --peer\n"); return 1; }
    umt_ep_t *eps[AM_QPS_MAX];
    uint32_t rkeys[AM_QPS_MAX];
    if (!ports_s) eng_ports[0] = AM_CTRL_PORT_DEFAULT;
    for (int e = 0; e < qps; e++) {
        int pe = e % np;
        eps[e] = umt_connect_p(peer, eng_ports[pe], pe);
        if (!eps[e]) return 1;
    }
    for (int e = 0; e < qps; e++)
        for (;;)
            if (umt_ep_progress(eps[e]) != 0) { fprintf(stderr, "FAIL connect ep %d (engine %d)\n", e, e % np); return 1; }
            else if (umt_ep_ready(eps[e])) break;
    uint64_t remote_addr = umt_ep_peer_vaddr(eps[0]);
    for (int e = 0; e < qps; e++) rkeys[e] = umt_ep_peer_rkey(eps[e]);

    struct am_result R;
    if (ctrl_recv_buf(eps[0], ctrl, cmr, sizeof R)) { fprintf(stderr, "FAIL recv result\n"); return 1; }
    memcpy(&R, ctrl, sizeof R);
    if (R.neng < 0 || R.neng > AM_ENG_MAX) R.neng = AM_ENG_MAX;   /* defensive */
    if (R.gpu_n < 0 || R.gpu_n > 8) R.gpu_n = 0;
    json_sanitize(R.gpu_err); json_sanitize(R.h2d_err); json_sanitize(R.d2h_err);

    char ts[40]; ts_iso(ts, sizeof ts);
    printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"ts_srv\":\"%s\",\"mode\":\"%s\","
           "\"m\":\"m1_gpu_rw\",\"total\":%llu,\"reps\":%d,\"gpu_rw_gbps\":%.3f,"
           "\"gpu_probe_gbps\":%.3f,\"gpu_ok\":%d,\"per_rep\":[",
           ts, R.ts, alloc, R.total, R.gpu_n, R.gpu_rw_gbps, R.gpu_probe_gbps, R.gpu_ok);
    for (int i = 0; i < R.gpu_n; i++) printf("%s%.3f", i ? "," : "", R.gpu_reps[i]);
    printf("],\"gpu_err\":\"%s\"}\n", R.gpu_err);

    ts_iso(ts, sizeof ts);
    printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"ts_srv\":\"%s\",\"mode\":\"%s\","
           "\"m\":\"m2_memcpy\",\"h2d_gbps\":%.3f,\"d2h_gbps\":%.3f,"
           "\"h2d_err\":\"%s\",\"d2h_err\":\"%s\",\"note\":\"%s\"}\n",
           ts, R.ts, alloc, R.h2d_gbps, R.d2h_gbps, R.h2d_err, R.d2h_err,
           (!strcmp(alloc, "device") || !strcmp(alloc, "managed"))
               ? "h2d=hstage->modebuf(kind H2D), d2h=modebuf->hstage(kind D2H)"
               : "h2d=modebuf->dstage(kind H2D), d2h=dstage->modebuf(kind D2H)");

    ts_iso(ts, sizeof ts);
    printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"ts_srv\":\"%s\",\"mode\":\"%s\","
           "\"m\":\"m3_cpu_memcpy\",\"cpu_memcpy_gbps\":%.3f}\n",
           ts, R.ts, alloc, R.cpu_memcpy_gbps);

    ts_iso(ts, sizeof ts);
    printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"ts_srv\":\"%s\",\"mode\":\"%s\","
           "\"m\":\"m4_reg\",\"engines\":%d,\"reg_ok\":[",
           ts, R.ts, alloc, R.neng);
    for (int e = 0; e < R.neng; e++) printf("%s%d", e ? "," : "", R.reg_ok[e]);
    printf("],\"reg_errno\":[");
    for (int e = 0; e < R.neng; e++) printf("%s%d", e ? "," : "", R.reg_errno[e]);
    printf("]}\n");

    /* valid eps = server exported that engine's region */
    umt_ep_t *veps[AM_QPS_MAX];
    uint32_t vrkeys[AM_QPS_MAX];
    int vq = 0;
    for (int e = 0; e < qps; e++)
        if (rkeys[e]) { veps[vq] = eps[e]; vrkeys[vq] = rkeys[e]; vq++; }

    ts_iso(ts, sizeof ts);
    if (vq == 0) {
        printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"mode\":\"%s\","
               "\"m\":\"m5_rdma_write\",\"skipped\":\"no registrable export\"}\n",
               ts, alloc);
    } else {
        void *src = malloc(total + AM_FLAG_BYTES);
        if (!src) { fprintf(stderr, "FAIL malloc src\n"); return 1; }
        kvfill(src, total);
        umt_mr_t *smr[AM_ENG_MAX] = {0};
        uint32_t slkeys[AM_ENG_MAX] = {0};
        int sng_ok = 1;
        for (int e = 0; e < np; e++) {
            smr[e] = umt_reg_mr_on(e, src, total + AM_FLAG_BYTES);
            if (!smr[e]) { fprintf(stderr, "FAIL reg src engine %d\n", e); sng_ok = 0; }
            else slkeys[e] = umt_mr_lkey(smr[e]);
        }
        if (!sng_ok) return 1;
        uint32_t vlkeys[AM_QPS_MAX];
        for (int e = 0; e < vq; e++) vlkeys[e] = slkeys[e % np];
        uint8_t exp[3][16];
        exp_windows_kv(total, exp);
        double rep_s[8] = {0};
        int ok_reps = 0, verified = 1;
        for (int rep = 0; rep < reps && rep < 8; rep++) {
            double s = 0;
            int rc = rdma_write_striped(veps, vq, src, total, chunk, depth,
                                        remote_addr, vrkeys, vlkeys, np, exp, &s);
            if (rc == -2) { verified = 0; break; }
            if (rc == -1) { fprintf(stderr, "FAIL m5 move rep %d\n", rep); return 1; }
            rep_s[rep] = (double)total / s / 1e9;
            ok_reps++;
        }
        double mean = 0;
        for (int i = 0; i < ok_reps; i++) mean += rep_s[i];
        if (ok_reps) mean /= ok_reps;
        printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"mode\":\"%s\","
               "\"m\":\"m5_rdma_write\",\"gbps\":%.3f,\"reps\":%d,\"per_rep\":[",
               ts, alloc, mean, ok_reps);
        for (int i = 0; i < ok_reps; i++) printf("%s%.3f", i ? "," : "", rep_s[i]);
        printf("],\"pattern_verified\":%s,\"qps\":%d,\"engines\":%d}\n",
               verified ? "true" : "false", vq, np);
        for (int e = 0; e < AM_ENG_MAX; e++) if (smr[e]) umt_dereg_mr(smr[e]);
        free(src);
    }

    /* m6: hostreg only */
    ts_iso(ts, sizeof ts);
    if (strcmp(alloc, "hostreg") || vq == 0) {
        printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"mode\":\"%s\","
               "\"m\":\"m6_concurrent\",\"skipped\":\"%s\"}\n",
               ts, alloc, strcmp(alloc, "hostreg") ? "not hostreg" : "not registrable");
        uint64_t fin = 3;
        memcpy(ctrl, &fin, 8);
        if (ctrl_send_buf(eps[0], ctrl, cmr, 8)) return 1;
        return 0;
    }
    uint64_t cmd = 2;
    memcpy(ctrl, &cmd, 8);
    if (ctrl_send_buf(eps[0], ctrl, cmr, 8)) return 1;
    uint64_t go = 0;
    if (ctrl_recv_buf(eps[0], ctrl, cmr, 8)) { fprintf(stderr, "FAIL recv m6go\n"); return 1; }
    memcpy(&go, ctrl, 8);
    if (go == 6) {                                     /* server gpu unusable */
        struct am_m6res m6;
        if (ctrl_recv_buf(eps[0], ctrl, cmr, sizeof m6)) return 1;
        memcpy(&m6, ctrl, sizeof m6);
        json_sanitize(m6.reason);
        ts_iso(ts, sizeof ts);
        printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"mode\":\"%s\","
               "\"m\":\"m6_concurrent\",\"concurrent_ok\":false,"
               "\"kernel_iters\":0,\"reason\":\"%s\"}\n", ts, alloc, m6.reason);
        return 0;                                      /* m6 terminal, no FIN */
    }
    if (go != 5) { fprintf(stderr, "FAIL m6go %llu\n", (unsigned long long)go); return 1; }

    void *srcb = malloc(half);
    if (!srcb) return 1;
    uint64_t *sp = (uint64_t *)srcb;
    for (size_t i = 0; i < half / 8; i++) sp[i] = h_pat((uint64_t)i, AM_SEED_B);
    umt_mr_t *bmr[AM_ENG_MAX] = {0};
    uint32_t blkeys[AM_ENG_MAX] = {0};
    for (int e = 0; e < np; e++) {
        bmr[e] = umt_reg_mr_on(e, srcb, half);
        if (!bmr[e]) { fprintf(stderr, "FAIL reg B engine %d\n", e); return 1; }
        blkeys[e] = umt_mr_lkey(bmr[e]);
    }
    uint32_t vbl[AM_QPS_MAX];
    for (int e = 0; e < vq; e++) vbl[e] = blkeys[e % np];
    uint8_t expb[3][16];
    exp_windows_pat(half, AM_SEED_B, expb);
    int pushed = 0, bverified = 1;
    for (int p = 0; p < passes; p++) {
        double s = 0;
        int rc = rdma_write_striped(veps, vq, srcb, half, chunk, depth,
                                    remote_addr + half, vrkeys, vbl, np, expb, &s);
        if (rc == -2) { bverified = 0; break; }
        if (rc == -1) { fprintf(stderr, "FAIL m6 push pass %d\n", p); return 1; }
        pushed++;
    }
    if (umt_kv_flag_post(eps[0], remote_addr + total, rkeys[0], 1)) { fprintf(stderr, "FAIL m6 flag post\n"); return 1; }
    while (umt_rdma_posted(eps[0]) > 0)
        if (umt_rdma_poll(eps[0], depth) < 0) { fprintf(stderr, "FAIL m6 flag drain (posted=%d)\n", umt_rdma_posted(eps[0])); return 1; }
    /* m6 terminal: recv the result next (server sends it after verify);
     * no FIN send — the flag IS the completion signal, and a bilateral
     * send here would race the server's result send (RNR deadlock) */

    struct am_m6res m6;
    if (ctrl_recv_buf(eps[0], ctrl, cmr, sizeof m6)) { fprintf(stderr, "FAIL recv m6res\n"); return 1; }
    memcpy(&m6, ctrl, sizeof m6);
    json_sanitize(m6.reason);
    ts_iso(ts, sizeof ts);
    printf("{\"kind\":\"e0_point\",\"ts\":\"%s\",\"mode\":\"%s\","
           "\"m\":\"m6_concurrent\",\"concurrent_ok\":%s,\"a_ok\":%d,\"b_ok\":%d,"
           "\"memcpy_probe_ok\":%d,\"kernel_iters\":%u,\"overlap_secs\":%.3f,"
           "\"nic_passes\":%d,\"pattern_verified\":%s,\"reason\":\"%s\"}\n",
           ts, alloc, m6.concurrent_ok ? "true" : "false", m6.a_ok, m6.b_ok,
           m6.memcpy_probe_ok, m6.kernel_iters, m6.overlap_secs, pushed,
           bverified ? "true" : "false", m6.reason);
    for (int e = 0; e < AM_ENG_MAX; e++) if (bmr[e]) umt_dereg_mr(bmr[e]);
    free(srcb);
    return 0;
}
