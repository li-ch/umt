/*
 * core_test.c — umt core end-to-end test on the real RoCE link (S2 gate
 * before the NCCL plugin runs). Client/server pair like rw_pingpong: the
 * server accepts, receives pattern-filled messages across the size grid,
 * verifies byte-exact, and echoes back; the client verifies the echo.
 *
 * Exercises: umt_init, umt_listen/accept/connect (rendezvous + rc-qp
 * handshake), umt_reg_mr, umt_isend/umt_irecv/umt_test (chunking covers
 * >64KB sizes), sizes output.
 *
 * Build (in umt/): make test_core   (from ../bench/core_test.c)
 * Run: server box:  ./test_core --role server
 *      client box:  ./test_core --role client --peer <ip>   (prints PASS/FAIL)
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include <time.h>

#include "umt.h"

static const size_t SIZES[] = { 8, 4096, 65536, 264144, 1048576, 16777216 };
#define NSIZES (sizeof SIZES / sizeof SIZES[0])
#define ROUNDS 3

static uint64_t xs64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x * 11400714819323198485ULL;
}

static void fill(void *buf, size_t n, uint64_t seed)
{
    uint64_t *p = buf;
    uint64_t s = seed;
    for (size_t i = 0; i < n / 8; i++) p[i] = xs64(&s);
}

static bool verify(const void *buf, size_t n, uint64_t seed)
{
    const uint64_t *p = buf;
    uint64_t s = seed;
    for (size_t i = 0; i < n / 8; i++)
        if (p[i] != xs64(&s)) return false;
    return true;
}

static int fail(const char *what, size_t size, int round)
{
    fprintf(stderr, "FAIL: %s at size=%zu round=%d\n", what, size, round);
    return 1;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *role = "client", *peer = NULL;
    int port = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if (!strcmp(argv[i], "--peer") && i + 1 < argc) peer = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    }
    if (umt_init(NULL, -1) != 0) { fprintf(stderr, "FAIL: umt_init\n"); return 1; }

    const size_t maxsz = SIZES[NSIZES - 1];
    void *buf = malloc(maxsz);
    umt_mr_t *mr = umt_reg_mr(buf, maxsz);
    if (!mr) { fprintf(stderr, "FAIL: reg_mr\n"); return 1; }
    uint32_t lkey = umt_mr_lkey(mr);

    if (!strcmp(role, "server")) {
        umt_lsn_t *lsn = umt_listen(0);
        if (!lsn) { fprintf(stderr, "FAIL: listen\n"); return 1; }
        printf("server: port %d\n", umt_listen_port(lsn));
        umt_ep_t *ep = NULL;
        int announced = 0;
        for (;;) {
            if (!ep) ep = umt_accept(lsn);
            if (ep) {
                if (!announced) { printf("server: accepted, progressing\n"); announced = 1; }
                if (umt_ep_progress(ep) != 0) { fprintf(stderr, "FAIL: accept progress\n"); return 1; }
                if (umt_ep_ready(ep)) break;
            }
        }
        printf("server: ep ready\n");
        for (size_t si = 0; si < NSIZES; si++)
            for (int r = 0; r < ROUNDS; r++) {
                umt_req_t *rq = umt_irecv(ep, buf, SIZES[si], lkey);
                if (!rq) return fail("irecv", SIZES[si], r);
                int done = 0;
                while (!done)
                    if (umt_test(rq, &done, NULL) != 0) return fail("recv test", SIZES[si], r);
                if (!verify(buf, SIZES[si], 0xabc + si * 100 + r))
                    return fail("recv verify", SIZES[si], r);
                rq = umt_isend(ep, buf, SIZES[si], lkey);
                if (!rq) return fail("echo isend", SIZES[si], r);
                done = 0;
                while (!done)
                    if (umt_test(rq, &done, NULL) != 0) return fail("echo test", SIZES[si], r);
            }
        printf("server: PASS\n");
        return 0;
    }

    /* client */
    if (!peer) { fprintf(stderr, "client needs --peer\n"); return 1; }
    if (port == 0) { fprintf(stderr, "client needs --port (from server stdout)\n"); return 1; }
    umt_ep_t *ep = umt_connect(peer, port);
    if (!ep) { fprintf(stderr, "FAIL: connect\n"); return 1; }
    printf("client: socket up, progressing handshake\n");
    for (;;) {
        if (umt_ep_progress(ep) != 0) { fprintf(stderr, "FAIL: connect progress\n"); return 1; }
        if (umt_ep_ready(ep)) break;
    }
    printf("client: ep ready\n");
    for (size_t si = 0; si < NSIZES; si++)
        for (int r = 0; r < ROUNDS; r++) {
            fill(buf, SIZES[si], 0xabc + si * 100 + r);
            umt_req_t *rq = umt_isend(ep, buf, SIZES[si], lkey);
            if (!rq) return fail("isend", SIZES[si], r);
            int done = 0;
            while (!done)
                if (umt_test(rq, &done, NULL) != 0) return fail("send test", SIZES[si], r);
            rq = umt_irecv(ep, buf, SIZES[si], lkey);
            if (!rq) return fail("echo irecv", SIZES[si], r);
            done = 0;
            while (!done)
                if (umt_test(rq, &done, NULL) != 0) return fail("echo recv", SIZES[si], r);
            if (!verify(buf, SIZES[si], 0xabc + si * 100 + r))
                return fail("echo verify", SIZES[si], r);
            printf("client: size %9zu round %d ok\n", SIZES[si], r);
        }
    printf("client: PASS\n");
    return 0;
}
