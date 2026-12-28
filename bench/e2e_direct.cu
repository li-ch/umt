/*
 * e2e_direct.cu — UMA-rewrite E-RACE + E-CONS microbench.
 *
 * Question (docs/plans/2026-11-10-uma-rewrite.md): on unified-memory
 * accelerators the staged path is not the same path as on discrete
 * machines — the D2H stage now consumes the one shared memory system,
 * AND the GPU can produce directly into NIC-registered host memory over
 * the coherent link (r=0.755 measured in E0), a path that loses
 * instantly on discrete GPUs (GPU->host over PCIe ~0.1x). This bench
 * measures the full produce->arrive race and the decode-order
 * consumption rates.
 *
 * Roles (server=sp2 / client=sp1, kv_bench layout):
 *   server: hostreg slab + per-engine registration + listeners, exports
 *           the region, then FIN loop only (client verifies remotely).
 *   client: E-RACE legs, each pattern-fenced by RDMA-read probes:
 *             send_only      wire floor (slab pre-filled, untimed fill)
 *             staged_serial  k_fill(device) -> cudaMemcpy D2H -> send
 *             staged_piped   chunk-wise D2H copy pipelined into send
 *             direct_serial  k_fill(slab) -> send
 *             direct_piped   chunk-wise k_fill(slab) pipelined into send
 *           with --bg: a concurrent k_copy kernel loop on a second
 *           stream over a separate device buffer runs during the two
 *           pipelined legs (the shared-memory tax axis): report bg GB/s
 *           baseline vs during-leg. Then E-CONS legs (no wire):
 *           decode-order reads of the full buffer, device vs hostreg:
 *           seq, tok2k (2 KiB layer slices, 8192-token layer-major
 *           walk), tok256 (256 B slices).
 *
 * Scars honored: wr_id 0 only; register every buffer on the engine it
 * is posted from; pattern = position-dependent d_pat/h_pat with GLOBAL
 * word index so staged (copy) and direct (kernel) produce identical
 * bytes; cudaMemcpy on unified memory recorded, not assumed.
 *
 * Build (in umt/): make e2e_direct    (nvcc, pytorch:25.09 container)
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
#include <pthread.h>
#include <cuda_runtime.h>

#include "umt.h"

#define ED_CTRL_PORT_DEFAULT 18831
#define ED_QPS_MAX 8
#define ED_ENG_MAX 8
#define ED_CTRL_BYTES 4096
#define ED_BG_BYTES (256ULL << 20)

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

static uint64_t h_pat(uint64_t i, uint64_t seed)
{
    uint64_t x = i ^ (seed * 0x100000001B3ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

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

/* fill buf[base .. base+nwords) with d_pat(global index, seed) */
__global__ void k_fill_off(unsigned long long *buf, unsigned long long nwords,
                           unsigned long long seed, unsigned long long base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < nwords; i += stride) buf[base + i] = d_pat(base + i, seed);
}

__global__ void k_copy(unsigned long long *dst, const unsigned long long *src,
                       unsigned long long nwords)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < nwords; i += stride) dst[i] = src[i];
}

/* decode-order walk, layer-major layout: token t's layer-l slice sits
 * at l*(ntok*sw) + t*sw words; read token-major (t outer, l inner).
 * sw = slice words; ntok = tokens; L = layers. sink bounded 1024. */
__global__ void k_walk(const unsigned long long *buf, unsigned long long sw,
                       unsigned long long ntok, unsigned long long L,
                       unsigned long long *sink)
{
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; t < ntok; t += stride) {
        unsigned long long acc = 0;
        for (unsigned long long l = 0; l < L; l++) {
            const unsigned long long *s = buf + l * (ntok * sw) + t * sw;
            for (unsigned long long w = 0; w < sw; w++) acc ^= s[w];
        }
        if (t < 1024) sink[t] ^= acc;
    }
}

__global__ void k_seqread(const unsigned long long *buf, unsigned long long nwords,
                          unsigned long long *sink)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long acc = 0;
    for (; i < nwords; i += stride) acc ^= buf[i];
    if (threadIdx.x == 0 && blockIdx.x == 0) *sink = acc;
}

static void exp_windows_pat(size_t total, uint64_t seed, uint8_t exp[3][16])
{
    size_t offs[3] = { 0, total / 2, total >= 32 ? total - 16 : 0 };
    for (int w = 0; w < 3; w++) {
        uint64_t v0 = h_pat(offs[w] / 8, seed);
        uint64_t v1 = h_pat(offs[w] / 8 + 1, seed);
        memcpy(exp[w], &v0, 8);
        memcpy((uint8_t *)exp[w] + 8, &v1, 8);
    }
}

/* ------------------------------------------------------------- ctrl path */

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

/* -------------------------------------------------- striped send + fence */

struct send_ctx {
    umt_ep_t **eps;
    int qps;
    uint8_t *local;
    size_t total, chunk;
    int depth;
    uint64_t remote_addr;
    const uint32_t *rkeys;
    const uint32_t *lkeys;
    int np_engines;
};

/* post+reap loop (alloc_matrix pattern) with an optional per-chunk
 * prepare(offset,len) callback executed before each chunk's post — the
 * pipeline hook. t0 = first full-depth fill. */
static int striped_send(struct send_ctx *c, uint64_t seed,
                        void (*prepare)(void *, size_t, size_t), void *prep_arg,
                        double *secs, double *prep_secs, double *poll_secs)
{
    size_t stripe = (size_t)c->qps * c->chunk;
    size_t rounds = (c->total + stripe - 1) / stripe;
    int in_flight[ED_QPS_MAX] = {0};
    int round_idx[ED_QPS_MAX] = {0};
    size_t preped_round[ED_QPS_MAX] = {0};       /* next un-prepared round per ep */
    uint64_t t0 = 0;
    uint64_t prep_ns = 0, poll_ns = 0;
    int any_posted = 0;
    size_t total_chunks = 0;
    for (int e = 0; e < c->qps; e++) {
        size_t last = (size_t)rounds * stripe + (size_t)e * c->chunk;
        size_t nch = rounds;
        if (last - c->chunk >= c->total) nch = 0;
        total_chunks += nch;
    }
    int fill_mode = total_chunks <= (size_t)c->qps * c->depth;

    for (;;) {
        int all_done = 1;
        for (int e = 0; e < c->qps; e++) {
            while (in_flight[e] < c->depth && round_idx[e] < rounds) {
                size_t off = (size_t)round_idx[e] * stripe + (size_t)e * c->chunk;
                if (off >= c->total) break;
                size_t nn = c->total - off;
                if (nn > c->chunk) nn = c->chunk;
                if (prepare && (size_t)round_idx[e] >= preped_round[e]) {
                    uint64_t ps = now_ns();
                    prepare(prep_arg, off, nn);          /* produce/copy chunk */
                    prep_ns += now_ns() - ps;
                    preped_round[e] = (size_t)round_idx[e] + 1;
                }
                if (umt_rdma_write(c->eps[e], c->remote_addr + off, c->rkeys[e],
                                   c->local + off, nn, c->lkeys[e], 0))
                    return -1;
                in_flight[e]++;
                round_idx[e]++;
                any_posted = 1;
                if (!fill_mode && t0 == 0) {
                    int full = 1;
                    for (int k = 0; k < c->qps; k++)
                        if (in_flight[k] < c->depth) full = 0;
                    if (full) t0 = now_ns();
                }
            }
            if (round_idx[e] < rounds &&
                ((size_t)round_idx[e] * stripe + (size_t)e * c->chunk) < c->total)
                all_done = 0;
            if (in_flight[e] > 0) all_done = 0;
        }
        if (all_done && any_posted) break;
        for (int e = 0; e < c->qps; e++) {
            uint64_t ps = now_ns();
            int reaped = umt_rdma_poll(c->eps[e], c->depth);
            if (reaped < 0) return -1;
            poll_ns += now_ns() - ps;
            if (reaped > 0 && fill_mode && t0 == 0) t0 = now_ns();
            in_flight[e] -= reaped;
        }
    }

    /* fence: RDMA-read probes head/mid/tail vs expected pattern windows */
    uint8_t probe[3][16];
    umt_mr_t *tmr[ED_ENG_MAX] = {0};
    for (int e = 0; e < c->qps; e++) {
        int pe = e % c->np_engines;
        if (!tmr[pe]) tmr[pe] = umt_reg_mr_on(pe, probe, sizeof probe);
        if (!tmr[pe]) return -1;
    }
    size_t offs[3] = { 0, c->total / 2, c->total >= 32 ? c->total - 16 : 0 };
    for (int s = 0; s < 3; s++)
        if (umt_rdma_read(c->eps[s % c->qps], probe[s], 16,
                          umt_mr_lkey(tmr[(s % c->qps) % c->np_engines]),
                          c->remote_addr + offs[s], c->rkeys[s % c->qps], 0)) return -1;
    for (int e = 0; e < c->qps; e++)
        while (umt_rdma_posted(c->eps[e]) > 0)
            if (umt_rdma_poll(c->eps[e], 8) < 0) return -1;
    uint8_t exp[3][16];
    exp_windows_pat(c->total, seed, exp);
    bool ok = true;
    for (int s = 0; s < 3; s++)
        ok = ok && memcmp(probe[s], exp[s], 16) == 0;
    for (int e = 0; e < ED_ENG_MAX; e++)
        if (tmr[e]) umt_dereg_mr(tmr[e]);
    if (!ok) { fprintf(stderr, "ed: pattern verify FAILED\n"); return -2; }
    *secs = (double)(now_ns() - t0) / 1e9;
    if (prep_secs) *prep_secs = (double)prep_ns / 1e9;
    if (poll_secs) *poll_secs = (double)poll_ns / 1e9;
    return 0;
}

/* ------------------------------------------- pipelined producers (v2)
 * Per-chunk cudaStreamSynchronize costs ~1 ms on this platform (the same
 * interrupt wall observed on event-poll verbs), so chunk-wise
 * produce+sync pipelines run at 4-6 GB/s regardless of path. The zero-sync
 * pattern: a PERSISTENT kernel (direct) or a copy THREAD (staged) sets a
 * per-chunk bit in PINNED host flags after a system fence; the sender
 * spin-reads the flag word (host memory, ns) before posting each chunk.
 * This is the same generation-flag protocol the transport's C5 handoff
 * uses, applied to production. */

#define ED_FLAG_WORDS 16                 /* 1024 chunks max */
static volatile uint64_t *prod_flags = NULL;   /* pinned host */

__global__ void k_fill_persist(unsigned long long *buf,
                               unsigned long long chunk_words,
                               unsigned long long nwords,
                               unsigned long long seed,
                               unsigned long long *flags)
{
    unsigned long long nchunks = (nwords + chunk_words - 1) / chunk_words;
    for (unsigned long long c = blockIdx.x; c < nchunks; c += gridDim.x) {
        unsigned long long base = c * chunk_words;
        unsigned long long end = base + chunk_words;
        if (end > nwords) end = nwords;
        for (unsigned long long i = base + threadIdx.x; i < end; i += blockDim.x)
            buf[i] = d_pat(i, seed);
        __threadfence_system();
        if (threadIdx.x == 0)
            atomicOr_system(flags + (c >> 6), 1ULL << (c & 63));
    }
}

struct piped_ctx {
    uint8_t *slab;
    uint8_t *dev;                 /* NULL for direct */
    uint64_t seed;
    cudaStream_t stream;
    int blocks;
    size_t chunk;                 /* pipeline chunk bytes */
    unsigned long long nw;        /* total words */
};

static struct piped_ctx *g_pc = NULL;
static pthread_t copy_th;
static int copy_th_live = 0;

static void *copy_thread(void *arg)
{
    struct piped_ctx *p = (struct piped_ctx *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(17, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    unsigned long long chunk_words = p->chunk / 8;
    unsigned long long nchunks = (p->nw + chunk_words - 1) / chunk_words;
    /* coalesced copies: one cudaMemcpy per 16 send-chunks (64 MiB at the
     * default chunk). Per-4-MiB copies hit the platform's ~1 ms per-op
     * wall and run at 5 GB/s; coalescing is what real staged backends do
     * (run-coalesced gathers) and is the fair pipelined baseline. */
    const unsigned long long B = 16;
    for (unsigned long long b = 0; b < nchunks; b += B) {
        unsigned long long e = b + B;
        if (e > nchunks) e = nchunks;
        size_t off = (size_t)b * p->chunk;
        size_t len = (size_t)(e - b) * p->chunk;
        if (off + len > p->nw * 8) len = (size_t)(p->nw * 8) - off;
        cudaError_t ce2 = cudaMemcpy(p->slab + off, p->dev + off, len,
                                     cudaMemcpyDeviceToHost);
        if (ce2 != cudaSuccess) { fprintf(stderr, "ed: copy-thread D2H failed: %s\n",
                                         cudaGetErrorString(ce2)); exit(1); }
        for (unsigned long long c = b; c < e; c++)
            __sync_fetch_and_or((uint64_t *)prod_flags + (c >> 6), 1ULL << (c & 63));
    }
    return NULL;
}

/* sender-side prepare: wait for chunk's production flag */
static void prep_wait(void *arg, size_t off, size_t len)
{
    (void)arg; (void)len;
    struct piped_ctx *p = g_pc;
    unsigned long long c = off / p->chunk;
    uint64_t bit = 1ULL << (c & 63);
    while (!(prod_flags[c >> 6] & bit)) ;
}

static void flags_reset(void)
{
    for (int i = 0; i < ED_FLAG_WORDS; i++) prod_flags[i] = 0;
}

static int slab_pinned = 0;      /* cudaHostRegister succeeded */

/* ------------------------------------------------- bg kernel (A2 tax) */

static unsigned long long *bg_a = NULL, *bg_b = NULL;
static cudaStream_t bg_stream;

struct bg_arg { uint64_t stop_ns; unsigned long long bgnw; uint64_t bytes, elapsed; };

static void *bg_thread(void *arg)
{
    struct bg_arg *a = (struct bg_arg *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(19, &set);                       /* own core: no spin contention with the poll loop */
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    uint64_t launches = 0;
    uint64_t t0 = now_ns();
    while (now_ns() < a->stop_ns) {
        k_copy<<<256, 256, 0, bg_stream>>>(bg_b, (const unsigned long long *)bg_a, a->bgnw);
        launches++;
    }
    cudaStreamSynchronize(bg_stream);
    a->elapsed = now_ns() - t0;
    a->bytes = launches * ED_BG_BYTES;            /* k_copy r+w = full buffer */
    return NULL;
}

/* =================================================================== */

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *role = "client", *peer = NULL, *ports_s = NULL;
    int cpu_pin = -1, qps = 2, depth = 32, reps = 3, bg = 0, cons = 1;
    size_t chunk = 4ULL << 20;
    size_t total = 448ULL << 20;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if (!strcmp(argv[i], "--peer") && i + 1 < argc) peer = argv[++i];
        else if (!strcmp(argv[i], "--ports") && i + 1 < argc) ports_s = argv[++i];
        else if (!strcmp(argv[i], "--total") && i + 1 < argc) total = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--qps") && i + 1 < argc) qps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bg")) bg = 1;
        else if (!strcmp(argv[i], "--no-cons")) cons = 0;
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu_pin = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (qps < 1 || qps > ED_QPS_MAX) { fprintf(stderr, "--qps 1..%d\n", ED_QPS_MAX); return 1; }
    if (total < (16ULL << 20)) { fprintf(stderr, "--total too small\n"); return 1; }
    if (cpu_pin >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_pin, &set);
        if (sched_setaffinity(0, sizeof set, &set))
            fprintf(stderr, "warn: pin cpu %d failed\n", cpu_pin);
    }

    if (umt_init(NULL, -1) != 0) { fprintf(stderr, "FAIL umt_init\n"); return 1; }
    int np = umt_port_count();
    if (np < 1) np = 1;
    int eng_ports[ED_ENG_MAX] = {0};
    if (ports_s) {
        char buf[128];
        snprintf(buf, sizeof buf, "%s", ports_s);
        char *save = NULL;
        int i = 0;
        for (char *tok = strtok_r(buf, ",", &save); tok && i < ED_ENG_MAX;
             tok = strtok_r(NULL, ",", &save))
            eng_ports[i++] = atoi(tok);
    } else eng_ports[0] = ED_CTRL_PORT_DEFAULT;

    uint8_t ctrl[ED_CTRL_BYTES];
    memset(ctrl, 0, sizeof ctrl);
    umt_mr_t *cmr = umt_reg_mr_on(0, ctrl, sizeof ctrl);
    if (!cmr) { fprintf(stderr, "FAIL reg ctrl\n"); return 1; }

    /* ---------------- server: slab + listeners + export, FIN loop ----- */
    if (!strcmp(role, "server")) {
        uint8_t *slab = NULL;
        if (posix_memalign((void **)&slab, 4096, total)) { fprintf(stderr, "FAIL slab\n"); return 1; }
        memset(slab, 0, total);
        umt_mr_t *eng_mr[ED_ENG_MAX] = {0};
        for (int e = 0; e < np; e++) {
            eng_mr[e] = umt_reg_mr_on(e, slab, total);
            if (!eng_mr[e]) { fprintf(stderr, "FAIL reg slab engine %d: %s\n", e, strerror(errno)); return 1; }
        }
        printf("server: slab %zu registered on %d engines\n", total, np);
        umt_lsn_t *lsns[ED_ENG_MAX];
        for (int e = 0; e < np; e++) {
            lsns[e] = umt_listen_p(0, e);
            if (!lsns[e]) return 1;
            printf("server: port %d engine %d\n", umt_listen_port(lsns[e]), e);
        }
        fflush(stdout);
        umt_ep_t *eps[ED_QPS_MAX];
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
        for (;;) {
            uint64_t cmd = 0;
            if (ctrl_recv_buf(eps[0], ctrl, cmr, 8)) { fprintf(stderr, "FAIL recv cmd\n"); return 1; }
            memcpy(&cmd, ctrl, 8);
            if (cmd == 3) break;
            fprintf(stderr, "server: unknown cmd %llu\n", (unsigned long long)cmd);
            return 1;
        }
        printf("server: done\n");
        return 0;
    }

    /* ---------------- client: E-RACE + E-CONS ------------------------- */
    if (!peer) { fprintf(stderr, "client needs --peer\n"); return 1; }
    umt_ep_t *eps[ED_QPS_MAX];
    uint32_t rkeys[ED_QPS_MAX];
    for (int e = 0; e < qps; e++) {
        int pe = e % np;
        eps[e] = umt_connect_p(peer, eng_ports[pe], pe);
        if (!eps[e]) return 1;
    }
    for (int e = 0; e < qps; e++)
        for (;;)
            if (umt_ep_progress(eps[e]) != 0) { fprintf(stderr, "FAIL connect ep %d\n", e); return 1; }
            else if (umt_ep_ready(eps[e])) break;
    uint64_t remote_addr = umt_ep_peer_vaddr(eps[0]);
    for (int e = 0; e < qps; e++) rkeys[e] = umt_ep_peer_rkey(eps[e]);

    /* allocations */
    uint8_t *slab = NULL, *dev = NULL;
    if (posix_memalign((void **)&slab, 4096, total)) { fprintf(stderr, "FAIL slab\n"); return 1; }
    memset(slab, 0, total);
    umt_mr_t *smr[ED_ENG_MAX] = {0};
    uint32_t slkeys[ED_ENG_MAX] = {0};
    for (int e = 0; e < np; e++) {
        smr[e] = umt_reg_mr_on(e, slab, total);
        if (!smr[e]) { fprintf(stderr, "FAIL reg slab engine %d\n", e); return 1; }
        slkeys[e] = umt_mr_lkey(smr[e]);
    }
    /* pin for efficient async D2H (E0 pinned mode = cudaHostAlloc+ibv_reg;
     * register-after-alloc is the mirror order; fall back if it refuses) */
    slab_pinned = (cudaHostRegister(slab, total, cudaHostRegisterDefault) == cudaSuccess);
    printf("client: slab cudaHostRegister %s\n", slab_pinned ? "ok" : "FAILED (pageable fallback)");
    /* pinned production flags (device-atomic-observable from host) */
    {
        cudaError_t fe = cudaHostAlloc((void **)&prod_flags, ED_FLAG_WORDS * sizeof(uint64_t), cudaHostAllocDefault);
        if (fe != cudaSuccess || !prod_flags) { fprintf(stderr, "FAIL flags alloc\n"); return 1; }
    }
    flags_reset();
    cudaError_t ce = cudaMalloc((void **)&dev, total);
    if (ce != cudaSuccess) { fprintf(stderr, "FAIL cudaMalloc dev: %s\n", cudaGetErrorString(ce)); return 1; }
    cudaMemset(dev, 0, total);

    int sm = 8;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
    int blocks = sm * 32; if (blocks < 64) blocks = 64; if (blocks > 4096) blocks = 4096;
    unsigned long long nw = (unsigned long long)total / 8;
    cudaStream_t s0;
    cudaStreamCreate(&s0);

    struct send_ctx sc;
    sc.eps = eps; sc.qps = qps; sc.local = slab; sc.total = total;
    sc.chunk = chunk; sc.depth = depth; sc.remote_addr = remote_addr;
    sc.rkeys = rkeys; sc.np_engines = np;
    uint32_t vlkeys[ED_QPS_MAX];
    for (int e = 0; e < qps; e++) vlkeys[e] = slkeys[e % np];
    sc.lkeys = vlkeys;

    struct piped_ctx pc_s, pc_d;
    pc_s.slab = slab; pc_s.dev = dev; pc_s.stream = s0; pc_s.blocks = blocks;
    pc_s.chunk = chunk; pc_s.nw = nw;
    pc_d = pc_s; pc_d.dev = NULL;

    char ts[40];
    int verified_all = 1;

    /* E-RACE: legs 0..4, reps each, pattern-fenced per rep */
    for (int leg = 0; leg < 5; leg++) {
        const char *names[5] = { "send_only", "staged_serial", "staged_piped",
                                 "direct_serial", "direct_piped" };
        for (int rep = 0; rep < reps; rep++) {
            uint64_t seed = 0xEDB000ULL + (uint64_t)leg * 16 + (uint64_t)rep;
            uint64_t t0 = 0, t1 = 0, t2 = 0;
            double send_s = 0, prep_s = 0, poll_s = 0;
            int rc = 0;
            pc_s.seed = seed; pc_d.seed = seed;

            if (leg == 0) {
                /* pre-fill slab untimed: the wire floor reference */
                k_fill_off<<<blocks, 256, 0, s0>>>((unsigned long long *)slab, nw, seed, 0);
                cudaStreamSynchronize(s0);
                t0 = t1 = t2 = now_ns();
            } else t0 = now_ns();
            if (leg == 1) {
                k_fill_off<<<blocks, 256, 0, s0>>>((unsigned long long *)dev, nw, seed, 0);
                cudaStreamSynchronize(s0);
                t1 = now_ns();
                cudaMemcpy(slab, dev, total, cudaMemcpyDeviceToHost);
                t2 = now_ns();
            } else if (leg == 2) {
                /* staged pipelined: device image produced untimed (the
                 * copy thread is the staged mechanism under test) */
                k_fill_off<<<blocks, 256, 0, s0>>>((unsigned long long *)dev, nw, seed, 0);
                cudaStreamSynchronize(s0);
                t1 = t2 = now_ns();
                flags_reset();
                g_pc = &pc_s;
                pthread_create(&copy_th, NULL, copy_thread, &pc_s);
                copy_th_live = 1;
            } else if (leg == 3) {
                k_fill_off<<<blocks, 256, 0, s0>>>((unsigned long long *)slab, nw, seed, 0);
                cudaStreamSynchronize(s0);
                t1 = t2 = now_ns();
            } else {
                /* direct pipelined: persistent kernel + flag protocol */
                t1 = t2 = now_ns();
                flags_reset();
                g_pc = &pc_d;
                k_fill_persist<<<blocks, 256, 0, s0>>>(
                    (unsigned long long *)slab, chunk / 8, nw, seed,
                    (unsigned long long *)prod_flags);
            }

            uint64_t send_t1;
            if (leg == 2 || leg == 4) rc = striped_send(&sc, seed, prep_wait, g_pc, &send_s, &prep_s, &poll_s);
            else rc = striped_send(&sc, seed, NULL, NULL, &send_s, NULL, NULL);
            if (leg == 2 && copy_th_live) { pthread_join(copy_th, NULL); copy_th_live = 0; }
            if (leg == 4) {
                cudaError_t ke = cudaStreamSynchronize(s0);
                if (ke != cudaSuccess) { fprintf(stderr, "ed: persist kernel: %s\n", cudaGetErrorString(ke)); return 1; }
            }
            send_t1 = now_ns();
            if (rc == -2) { verified_all = 0; break; }
            if (rc == -1) { fprintf(stderr, "FAIL leg %d rep %d\n", leg, rep); return 1; }

            ts_iso(ts, sizeof ts);
            printf("{\"kind\":\"e2e_race\",\"ts\":\"%s\",\"leg\":\"%s\",\"rep\":%d,"
                   "\"total\":%zu,\"chunk\":%zu,\"qps\":%d,\"pinned\":%d,"
                   "\"t_prod_ms\":%.3f,\"t_copy_ms\":%.3f,\"t_send_ms\":%.3f,"
                   "\"t_prep_ms\":%.3f,\"t_poll_ms\":%.3f,"
                   "\"t_e2e_ms\":%.3f,\"gbps_e2e\":%.3f,\"gbps_send\":%.3f,"
                   "\"pattern_ok\":true}\n",
                   ts, names[leg], rep, total, chunk, qps, slab_pinned,
                   (double)(t1 - t0) / 1e6, (double)(t2 - t1) / 1e6,
                   (double)(send_t1 - t2) / 1e6,
                   prep_s * 1e3, poll_s * 1e3,
                   (double)(send_t1 - t0) / 1e6,
                   (double)total / ((double)(send_t1 - t0) / 1e9) / 1e9,
                   (double)total / send_s / 1e9);
        }
    }

    /* A2 axis: bg kernel rate baseline, then during each pipelined leg
     * looped back-to-back for a 3 s window */
    if (bg) {
        ce = cudaMalloc((void **)&bg_a, ED_BG_BYTES);
        ce = ce == cudaSuccess ? cudaMalloc((void **)&bg_b, ED_BG_BYTES) : ce;
        if (ce != cudaSuccess) { fprintf(stderr, "FAIL bg alloc\n"); return 1; }
        cudaStreamCreate(&bg_stream);
        k_fill_off<<<blocks, 256, 0, bg_stream>>>(bg_a, ED_BG_BYTES / 8, 0xB0B0ULL, 0);
        cudaStreamSynchronize(bg_stream);

        struct bg_arg base = { now_ns() + 2000000000ULL, ED_BG_BYTES / 8, 0, 0 };
        bg_thread(&base);
        ts_iso(ts, sizeof ts);
        printf("{\"kind\":\"e2e_bg\",\"ts\":\"%s\",\"during\":\"baseline\","
               "\"bg_gbps\":%.3f,\"secs\":%.3f}\n", ts,
               (double)base.bytes / ((double)base.elapsed / 1e9) / 1e9,
               (double)base.elapsed / 1e9);

        for (int mode = 0; mode < 2; mode++) {
            struct bg_arg bga = { now_ns() + 3000000000ULL, ED_BG_BYTES / 8, 0, 0 };
            pthread_t th;
            if (pthread_create(&th, NULL, bg_thread, &bga)) { fprintf(stderr, "FAIL bg thread\n"); return 1; }
            int legs_done = 0;
            double e2e_sum_ms = 0;
            while (now_ns() < bga.stop_ns) {
                uint64_t seed = 0xEDD000ULL + (uint64_t)mode * 16 + (uint64_t)legs_done;
                pc_s.seed = seed; pc_d.seed = seed;
                uint64_t l0 = now_ns();
                double ss = 0;
                if (mode == 0) {
                    /* staged: device image refreshed untimed; the copy
                     * thread is the staged mechanism under test */
                    k_fill_off<<<blocks, 256, 0, s0>>>((unsigned long long *)dev, nw, seed, 0);
                    cudaStreamSynchronize(s0);
                    flags_reset();
                    g_pc = &pc_s;
                    pthread_create(&copy_th, NULL, copy_thread, &pc_s);
                    copy_th_live = 1;
                } else {
                    flags_reset();
                    g_pc = &pc_d;
                    k_fill_persist<<<blocks, 256, 0, s0>>>(
                        (unsigned long long *)slab, chunk / 8, nw, seed,
                        (unsigned long long *)prod_flags);
                }
                int rc = striped_send(&sc, seed, prep_wait, g_pc, &ss, NULL, NULL);
                if (rc) { fprintf(stderr, "FAIL bg-mode %d leg %d\n", mode, legs_done); return 1; }
                if (mode == 0 && copy_th_live) { pthread_join(copy_th, NULL); copy_th_live = 0; }
                else if (mode == 1) cudaStreamSynchronize(s0);
                e2e_sum_ms += (double)(now_ns() - l0) / 1e6;
                legs_done++;
            }
            pthread_join(th, NULL);
            ts_iso(ts, sizeof ts);
            printf("{\"kind\":\"e2e_bg\",\"ts\":\"%s\",\"during\":\"%s\","
                   "\"bg_gbps\":%.3f,\"secs\":%.3f,\"legs\":%d,"
                   "\"leg_e2e_mean_ms\":%.3f}\n", ts,
                   mode == 0 ? "staged_piped" : "direct_piped",
                   (double)bga.bytes / ((double)bga.elapsed / 1e9) / 1e9,
                   (double)bga.elapsed / 1e9, legs_done,
                   legs_done ? e2e_sum_ms / legs_done : 0.0);
        }
    }

    /* E-CONS: decode-order reads, device vs hostreg */
    if (cons) {
        unsigned long long *sink = NULL;
        cudaMalloc((void **)&sink, 1024 * sizeof(unsigned long long));
        cudaMemset(sink, 0, 1024 * sizeof(unsigned long long));
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        struct { const char *name; unsigned long long sw; } pats[3] = {
            { "seq", 0 },
            { "tok2k", 2048 / 8 },
            { "tok256", 256 / 8 },
        };
        uint8_t *bufs[2] = { dev, slab };
        const char *bn[2] = { "device", "hostreg" };
        for (int b = 0; b < 2; b++) {
            for (int p = 0; p < 3; p++) {
                double g[8]; int ng = 0;
                for (int rep = 0; rep < 4; rep++) {
                    cudaEventRecord(ev0);
                    if (p == 0)
                        k_seqread<<<blocks, 256>>>((const unsigned long long *)bufs[b], nw, sink);
                    else {
                        unsigned long long sww = pats[p].sw;
                        unsigned long long ntok = 8192;         /* real context */
                        unsigned long long L = nw / (ntok * sww);
                        if (L == 0) L = 1;
                        k_walk<<<blocks, 256>>>((const unsigned long long *)bufs[b],
                                                sww, ntok, L, sink);
                    }
                    cudaEventRecord(ev1);
                    ce = cudaEventSynchronize(ev1);
                    if (ce != cudaSuccess) { fprintf(stderr, "cons fail: %s\n", cudaGetErrorString(ce)); return 1; }
                    float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                    if (rep >= 1 && ng < 8) g[ng++] = (double)total / ((double)ms / 1e3) / 1e9;
                }
                double mean = 0;
                for (int i = 0; i < ng; i++) mean += g[i];
                if (ng) mean /= ng;
                ts_iso(ts, sizeof ts);
                printf("{\"kind\":\"e2e_cons\",\"ts\":\"%s\",\"buf\":\"%s\","
                       "\"pattern\":\"%s\",\"gbps\":%.3f,\"reps\":%d}\n",
                       ts, bn[b], pats[p].name, mean, ng);
            }
        }
        cudaFree(sink);
    }

    uint64_t fin = 3;
    memcpy(ctrl, &fin, 8);
    if (ctrl_send_buf(eps[0], ctrl, cmr, 8)) return 1;
    printf("client: done (verified_all=%d)\n", verified_all);
    return 0;
}
