/*
 * net_plugin.c — ncclNet facade over the umt core (NCCL external network
 * plugin, ABI v6 + v7, tested against NCCL 2.27.7).
 *
 * Mapping (design §4.1):
 *   listen/accept/connect -> umt TCP rendezvous + rc-qp handshake
 *   isend/irecv/test      -> umt chunked send/recv with registered memory
 *   iflush                -> no-op (host-bounce memory is coherent)
 *   regMr                 -> ibv_reg_mr host registration (CPU bounce v1)
 *
 * Env: UMT_DEV (default rocep1s0f0), UMT_GID_INDEX (default auto),
 *      UMT_IFACE (default enp1s0f0np0), UMT_IF_IP (default: addr of UMT_IFACE).
 *
 * The plugin name NCCL logs is "umt". Build: see Makefile (libnccl-net.so).
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <unistd.h>
#include <pthread.h>
#include <ifaddrs.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include "nccl_abi.h"
#include "umt.h"

#define UMT_HANDLE_MAGIC_HI 0x554d5431ULL   /* "UMT1" in the high 32 bits */

static ncclDebugLogger_t nccl_log = NULL;
static pthread_mutex_t plugin_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t handle_counter = 0;

#define PLOG(fmt, ...) do { \
    if (nccl_log) nccl_log(NCCL_LOG_INFO, NCCL_NET, __FILE__, __LINE__, \
                           fmt, ##__VA_ARGS__); \
  } while (0)
#define PWARN(fmt, ...) do { \
    if (nccl_log) nccl_log(NCCL_LOG_WARN, NCCL_NET, __FILE__, __LINE__, \
                           fmt, ##__VA_ARGS__); \
  } while (0)

/* ------------------------------------------------------------ objects */

struct umt_handle_wire {
    uint64_t magic;      /* high 32 = UMT1, low 32 = per-listen counter */
    uint32_t ip;         /* IPv4 (network order) of the listening iface */
    uint32_t port;
    uint32_t pidx;       /* engine index: listeners alternate engines */
    uint8_t pad[NCCL_NET_HANDLE_MAXSIZE - 20];
};

struct umt_listen_comm {
    umt_lsn_t *lsn;
    struct umt_handle_wire wire;
    umt_ep_t *pending;   /* accepted endpoint walking to READY */
};

struct umt_comm {          /* send or recv comm */
    umt_ep_t *ep;
    uint64_t peer_magic;
};

struct umt_mhandle {
    umt_mr_t *mr;
};

struct umt_pend {          /* pending connect, keyed by handle magic */
    uint64_t magic;
    umt_ep_t *ep;
    struct umt_pend *next;
};
static struct umt_pend *pend_list = NULL;

struct umt_preq {          /* plugin request wrapper */
    umt_req_t *core;       /* NULL => immediate-done (flush) */
    int is_send;
    int n;
    umt_mr_t *tmp_mr[UMT_MAX_GROUP];  /* on-the-fly regs to free at completion */
};

/* ----------------------------------------------------------- utilities */

static const char *iface_ip(void)
{
    static char ipbuf[64];
    const char *ov = getenv("UMT_IF_IP");
    if (ov && ov[0]) {
        struct in_addr t;
        if (inet_pton(AF_INET, ov, &t) == 1) return ov;
    }
    const char *ifn = getenv("UMT_IFACE");
    if (!ifn) ifn = "enp1s0f0np0";
    struct ifaddrs *fa;
    if (getifaddrs(&fa) == 0) {
        for (struct ifaddrs *i = fa; i; i = i->ifa_next) {
            if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET) continue;
            if (!strcmp(i->ifa_name, ifn)) {
                inet_ntop(AF_INET, &((struct sockaddr_in *)i->ifa_addr)->sin_addr,
                          ipbuf, sizeof ipbuf);
                freeifaddrs(fa);
                return ipbuf;
            }
        }
        freeifaddrs(fa);
    }
    return "127.0.0.1";
}

/* get an lkey for (data,size): from mhandle when present, else register
 * on-the-fly (returned via *tmp for later dereg) */
static uint32_t lkey_for(umt_ep_t *ep, void *mhandle, void *data, size_t size,
                         umt_mr_t **tmp)
{
    *tmp = NULL;
    if (mhandle) return umt_mr_lkey(((struct umt_mhandle *)mhandle)->mr);
    umt_mr_t *m = umt_reg_mr_ep(ep, data, size);
    if (!m) return 0;
    *tmp = m;
    return umt_mr_lkey(m);
}

/* --------------------------------------------------- shared net v6/v7 */

static int umt_trace = 0;

/* hybrid size routing: below the threshold the bilateral rc-qp path
 * carries latency-sensitive traffic (LL protocol under NCCL); at or
 * above it the handshake socket streams the bytes over kernel TCP,
 * whose many-socket aggregate bypasses the ~11.4 GB/s RDMA write-engine
 * wall. Both ranks see the same sizes for a matched pair, so the same
 * threshold (an env, fleet-controlled) keeps sender and receiver on one
 * transport per message. UMT_HYBRID_THRESH=0 disables the TCP path. */
static size_t hybrid_thresh = (size_t)65536;

static ncclResult_t plugin_init(ncclDebugLogger_t logFunction)
{
    nccl_log = logFunction;
    umt_trace = getenv("UMT_DEBUG") != NULL;
    {
        const char *ht = getenv("UMT_HYBRID_THRESH");
        if (ht) hybrid_thresh = (size_t)strtoull(ht, NULL, 0);
        fprintf(stderr, "umt[hyb] plugin_init v2 loaded thresh=%zu\n",
                hybrid_thresh);
    }
    const char *dev = getenv("UMT_DEV");
    int gid = -1;
    const char *g = getenv("UMT_GID_INDEX");
    if (g) gid = atoi(g);
    if (umt_init(dev, gid) != 0) {
        PWARN("umt: init failed (dev %s gid %d)", dev ? dev : "rocep1s0f0", gid);
        return ncclInternalError;
    }
    PLOG("umt: core initialized (dev %s)", dev ? dev : "rocep1s0f0");
    return ncclSuccess;
}

static ncclResult_t plugin_devices(int *ndev)
{
    /* ONE NCCL net device: engines are striped internally — each channel's
     * listener alternates engines and the handle carries the index (NCCL
     * 2.27's multi-device external-plugin path rejects collectives) */
    *ndev = 1;
    return ncclSuccess;
}

static ncclResult_t plugin_listen(int dev, void *handle, void **listenComm)
{
    if (dev != 0) return ncclInvalidArgument;
    struct umt_listen_comm *lc = calloc(1, sizeof *lc);
    if (!lc) return ncclSystemError;
    /* alternate engines across successive listeners; channel k rides
     * engine k%N in both directions (deterministic, handle-carried) */
    static uint64_t alt = 0;
    int pidx = (int)(alt++ % (uint64_t)umt_port_count());
    lc->lsn = umt_listen_p(0, pidx);
    if (!lc->lsn) { free(lc); return ncclSystemError; }
    pthread_mutex_lock(&plugin_lock);
    lc->wire.magic = (UMT_HANDLE_MAGIC_HI << 32) | (++handle_counter);
    pthread_mutex_unlock(&plugin_lock);
    lc->wire.ip = 0;
    inet_pton(AF_INET, iface_ip(), &lc->wire.ip);
    lc->wire.port = (uint32_t)umt_listen_port(lc->lsn);
    lc->wire.pidx = (uint32_t)pidx;
    memcpy(handle, &lc->wire, sizeof lc->wire);
    *listenComm = lc;
    PLOG("umt: listen magic %llx port %u",
         (unsigned long long)lc->wire.magic, lc->wire.port);
    return ncclSuccess;
}

static ncclResult_t plugin_connect(int dev, void *handle, void **sendComm)
{
    *sendComm = NULL;
    struct umt_handle_wire *w = handle;
    if ((w->magic >> 32) != UMT_HANDLE_MAGIC_HI) {
        PWARN("umt: bad handle magic %llx", (unsigned long long)w->magic);
        return ncclInvalidArgument;
    }
    umt_ep_t *ep = NULL;
    pthread_mutex_lock(&plugin_lock);
    for (struct umt_pend *p = pend_list; p; p = p->next)
        if (p->magic == w->magic) { ep = p->ep; break; }
    pthread_mutex_unlock(&plugin_lock);
    if (!ep) {
        char ip[64];
        struct in_addr ia = { .s_addr = w->ip };
        inet_ntop(AF_INET, &ia, ip, sizeof ip);
        ep = umt_connect_p(ip, (int)w->port, (int)w->pidx);
        if (!ep) return ncclSystemError;
        struct umt_pend *p = malloc(sizeof *p);
        p->magic = w->magic;
        p->ep = ep;
        pthread_mutex_lock(&plugin_lock);
        p->next = pend_list;
        pend_list = p;
        pthread_mutex_unlock(&plugin_lock);
        PLOG("umt: connecting to %s:%u (magic %llx)", ip, w->port,
             (unsigned long long)w->magic);
    }
    if (umt_ep_progress(ep) != 0) {
        PWARN("umt: connect progress failed");
        return ncclSystemError;
    }
    if (umt_ep_ready(ep)) {
        struct umt_comm *c = calloc(1, sizeof *c);
        c->ep = ep;
        c->peer_magic = w->magic;
        *sendComm = c;
        PLOG("umt: send comm ready (magic %llx)", (unsigned long long)w->magic);
    }
    return ncclSuccess;   /* still pending: sendComm stays NULL */
}

static ncclResult_t plugin_accept(void *listenComm, void **recvComm)
{
    *recvComm = NULL;
    struct umt_listen_comm *lc = listenComm;
    if (!lc->pending) {
        lc->pending = umt_accept(lc->lsn);
        if (!lc->pending) return ncclSuccess;
        PLOG("umt: accepted rendezvous (magic %llx)",
             (unsigned long long)lc->wire.magic);
    }
    if (umt_ep_progress(lc->pending) != 0) {
        PWARN("umt: accept progress failed");
        return ncclSystemError;
    }
    if (umt_ep_ready(lc->pending)) {
        struct umt_comm *c = calloc(1, sizeof *c);
        c->ep = lc->pending;
        c->peer_magic = lc->wire.magic;
        *recvComm = c;
        lc->pending = NULL;
        PLOG("umt: recv comm ready (magic %llx)",
             (unsigned long long)lc->wire.magic);
    }
    return ncclSuccess;
}

static ncclResult_t plugin_regMr(void *comm, void *data, int size, int type,
                                 void **mhandle)
{
    /* the comm's own engine: cross-pd MRs cannot post to its QPs */
    umt_mr_t *m = umt_reg_mr_ep(((struct umt_comm *)comm)->ep,
                                data, (size_t)size);
    if (!m) {
        PWARN("umt: regMr failed size %d type %d", size, type);
        return ncclSystemError;
    }
    struct umt_mhandle *h = malloc(sizeof *h);
    h->mr = m;
    *mhandle = h;
    return ncclSuccess;
}

static ncclResult_t plugin_regMrDmaBuf(void *comm, void *data, size_t size,
                                       int type, uint64_t offset, int fd,
                                       void **mhandle)
{
    return ncclInvalidUsage;   /* not advertised in ptrSupport */
}

static ncclResult_t plugin_deregMr(void *comm, void *mhandle)
{
    struct umt_mhandle *h = mhandle;
    if (h) { umt_dereg_mr(h->mr); free(h); }
    return ncclSuccess;
}

static ncclResult_t plugin_isend(void *sendComm, void *data, int size, int tag,
                                 void *mhandle, void **request)
{
    struct umt_comm *c = sendComm;
    if (getenv("UMT_TRACE_API"))
        fprintf(stderr, "umt[api] isend size=%d tag=%d ep=%p\n", size, tag, c->ep);
    struct umt_preq *pr = calloc(1, sizeof *pr);
    if (!pr) return ncclSystemError;
    pr->is_send = 1;
    pr->n = 1;
    if (getenv("UMT_FRAME") ) {
        pr->core = umt_frame_isend(c->ep, data, (size_t)size);
        if (!pr->core) { free(pr); *request = NULL; return ncclSystemError; }
        *request = pr;
        return ncclSuccess;
    }
    if ((size_t)size >= hybrid_thresh && size > 0) {
        pr->core = umt_tcp_isend(c->ep, data, (size_t)size);
        if (!pr->core) { free(pr); *request = NULL; return ncclSystemError; }
        *request = pr;
        if (umt_trace)
            PLOG("umt: isend size=%d tag=%d TCP-routed", size, tag);
        return ncclSuccess;
    }
    umt_mr_t *tmp = NULL;
    uint32_t lkey = lkey_for(c->ep, mhandle, data, (size_t)size, &tmp);
    if (!lkey) {
        PWARN("umt: isend cannot register %p size %d", data, size);
        free(pr);
        *request = NULL;
        return ncclSystemError;
    }
    pr->tmp_mr[0] = tmp;
    pr->core = umt_isend(c->ep, data, (size_t)size, lkey);
    if (!pr->core) {
        PWARN("umt: isend core rejected size %d ep=%p", size, c->ep);
        if (tmp) umt_dereg_mr(tmp);
        free(pr);
        *request = NULL;
        return ncclSystemError;
    }
    *request = pr;
    if (umt_trace)
        PLOG("umt: isend size=%d tag=%d req=%p nchunks-sent", size, tag, pr);
    return ncclSuccess;
}

static ncclResult_t plugin_irecv(void *recvComm, int n, void **data, int *sizes,
                                 int *tags, void **mhandles, void **request)
{
    struct umt_comm *c = recvComm;
    if (getenv("UMT_TRACE_API")) {
        fprintf(stderr, "umt[api] irecv n=%d ep=%p", n, c->ep);
        for (int q = 0; q < n && q < 4; q++)
            fprintf(stderr, " s%d=%d", q, sizes[q]);
        fprintf(stderr, "\n");
    }
    if (n < 1 || n > UMT_MAX_GROUP) return ncclInvalidArgument;
    for (int i = 0; i < n; i++)
        if (sizes[i] < 0) return ncclInvalidArgument;   /* 0-size is legal */
    struct umt_preq *pr = calloc(1, sizeof *pr);
    if (!pr) return ncclSystemError;
    pr->is_send = 0;
    pr->n = n;
    size_t lens[UMT_MAX_GROUP];
    uint32_t lkeys[UMT_MAX_GROUP];
    size_t maxsz = 0;
    for (int i = 0; i < n; i++)
        if ((size_t)sizes[i] > maxsz) maxsz = (size_t)sizes[i];
    if (getenv("UMT_FRAME")) {
        for (int i = 0; i < n; i++) lens[i] = (size_t)sizes[i];
        pr->core = umt_frame_irecv_group(c->ep, n, data, lens);
        if (!pr->core) { free(pr); *request = NULL; return ncclSystemError; }
        *request = pr;
        return ncclSuccess;
    }
    if (maxsz >= hybrid_thresh) {
        for (int i = 0; i < n; i++) lens[i] = (size_t)sizes[i];
        pr->core = umt_tcp_irecv_group(c->ep, n, data, lens);
        if (!pr->core) { free(pr); *request = NULL; return ncclSystemError; }
        *request = pr;
        if (umt_trace)
            PLOG("umt: irecv n=%d TCP-routed (max %zu)", n, maxsz);
        return ncclSuccess;
    }
    for (int i = 0; i < n; i++) {
        umt_mr_t *tmp = NULL;
        lkeys[i] = lkey_for(c->ep, mhandles ? mhandles[i] : NULL, data[i],
                            (size_t)sizes[i], &tmp);
        if (!lkeys[i]) {
            PWARN("umt: irecv cannot register buf %d size %d", i, sizes[i]);
            for (int j = 0; j < i; j++)
                if (pr->tmp_mr[j]) umt_dereg_mr(pr->tmp_mr[j]);
            free(pr);
            *request = NULL;
            return ncclSystemError;
        }
        pr->tmp_mr[i] = tmp;
        lens[i] = (size_t)sizes[i];
    }
    pr->core = umt_irecv_group(c->ep, n, data, lens, lkeys);
    if (umt_trace)
        PLOG("umt: irecv n=%d sizes=%d..%d req=%p", n, sizes[0], sizes[n-1], pr);
    if (!pr->core) {
        PWARN("umt: irecv core rejected n=%d (sizes %d..%d)", n, sizes[0], sizes[n-1]);
        for (int i = 0; i < n; i++)
            if (pr->tmp_mr[i]) umt_dereg_mr(pr->tmp_mr[i]);
        free(pr);
        *request = NULL;
        return ncclSystemError;
    }
    *request = pr;
    return ncclSuccess;
}

static ncclResult_t plugin_iflush(void *recvComm, int n, void **data, int *sizes,
                                  void **mhandles, void **request)
{
    struct umt_preq *pr = calloc(1, sizeof *pr);
    if (!pr) return ncclSystemError;
    pr->core = NULL;          /* host memory: flush is a no-op */
    pr->n = 0;
    *request = pr;
    return ncclSuccess;
}

static ncclResult_t plugin_test(void *request, int *done, int *sizes)
{
    struct umt_preq *pr = request;
    if (!pr) { *done = 1; return ncclSuccess; }   /* NULL request: done */
    if (!pr->core) { *done = 1; return ncclSuccess; }
    if (getenv("UMT_TRACE_API") && pr->core)
        fprintf(stderr, "umt[api] test is_send=%d n=%d\n", pr->is_send, pr->n);
    int d = 0;
    size_t sz[UMT_MAX_GROUP];
    int rc = umt_test(pr->core, &d, sz);
    if (rc != 0)
        PWARN("umt: test rc=%d failed req=%p is_send=%d", rc, pr, pr->is_send);
    if (d && umt_trace)
        PLOG("umt: test done req=%p is_send=%d sizes[0]=%zu", pr, pr->is_send,
             pr->n ? sz[0] : 0);
    if (d) {
        if (getenv("UMT_TRACE_API"))
            fprintf(stderr, "umt[api] DONE is_send=%d n=%d s0=%zu\n",
                    pr->is_send, pr->n, pr->n ? sz[0] : 0);
        if (sizes)
            for (int i = 0; i < pr->n; i++) sizes[i] = (int)sz[i];
        for (int i = 0; i < UMT_MAX_GROUP; i++)
            if (pr->tmp_mr[i]) umt_dereg_mr(pr->tmp_mr[i]);
        free(pr);
    }
    *done = d;
    return rc == 0 ? ncclSuccess : ncclSystemError;
}

static ncclResult_t plugin_closeSend(void *sendComm)
{
    struct umt_comm *c = sendComm;
    umt_ep_close(c ? c->ep : NULL);
    free(c);
    return ncclSuccess;
}

static ncclResult_t plugin_closeRecv(void *recvComm)
{
    struct umt_comm *c = recvComm;
    umt_ep_close(c ? c->ep : NULL);
    free(c);
    return ncclSuccess;
}

static ncclResult_t plugin_closeListen(void *listenComm)
{
    struct umt_listen_comm *lc = listenComm;
    if (!lc) return ncclSuccess;
    if (lc->pending) umt_ep_close(lc->pending);
    umt_listen_close(lc->lsn);
    free(lc);
    return ncclSuccess;
}

/* ---------------------------------------------------------- v6 facade */

static ncclResult_t v6_getProperties(int dev, ncclNetProperties_v6_t *props)
{
    memset(props, 0, sizeof *props);
    props->name = "umt";
    props->guid = (uint64_t)dev + 1;   /* distinct per engine: NCCL rails on guid */
    props->ptrSupport = NCCL_PTR_HOST;
    props->speed = 200000;      /* Mbps */
    props->port = dev + 1;
    props->latency = 4.0f;      /* µs, S1 verbs ping-pong */
    props->maxComms = 64;
    props->maxRecvs = 1;
    return ncclSuccess;
}

const ncclNet_v6_t ncclNetPlugin_v6 = {
    .name = "umt",
    .init = plugin_init,
    .devices = plugin_devices,
    .getProperties = v6_getProperties,
    .listen = plugin_listen,
    .connect = plugin_connect,
    .accept = plugin_accept,
    .regMr = plugin_regMr,
    .regMrDmaBuf = plugin_regMrDmaBuf,
    .deregMr = plugin_deregMr,
    .isend = plugin_isend,
    .irecv = plugin_irecv,
    .iflush = plugin_iflush,
    .test = plugin_test,
    .closeSend = plugin_closeSend,
    .closeRecv = plugin_closeRecv,
    .closeListen = plugin_closeListen,
};

/* ---------------------------------------------------------- v7 facade */

static ncclResult_t v7_getProperties(int dev, ncclNetProperties_v7_t *props)
{
    memset(props, 0, sizeof *props);
    props->name = "umt";
    props->guid = (uint64_t)dev + 1;   /* distinct per engine (as v6) */
    props->ptrSupport = NCCL_PTR_HOST;
    props->speed = 200000;
    props->port = dev + 1;
    props->latency = 4.0f;
    props->maxComms = 64;
    props->maxRecvs = 1;
    props->netDeviceType = NCCL_NET_DEVICE_HOST;
    props->netDeviceVersion = 0;
    return ncclSuccess;
}

static ncclResult_t v7_connect(int dev, void *handle, void **sendComm,
                               ncclNetDeviceHandle_v7_t **sendDevComm)
{
    *sendDevComm = NULL;        /* host-only transport */
    return plugin_connect(dev, handle, sendComm);
}

static ncclResult_t v7_accept(void *listenComm, void **recvComm,
                              ncclNetDeviceHandle_v7_t **recvDevComm)
{
    *recvDevComm = NULL;
    return plugin_accept(listenComm, recvComm);
}

const ncclNet_v7_t ncclNetPlugin_v7 = {
    .name = "umt",
    .init = plugin_init,
    .devices = plugin_devices,
    .getProperties = v7_getProperties,
    .listen = plugin_listen,
    .connect = v7_connect,
    .accept = v7_accept,
    .regMr = plugin_regMr,
    .regMrDmaBuf = plugin_regMrDmaBuf,
    .deregMr = plugin_deregMr,
    .isend = plugin_isend,
    .irecv = plugin_irecv,
    .iflush = plugin_iflush,
    .test = plugin_test,
    .closeSend = plugin_closeSend,
    .closeRecv = plugin_closeRecv,
    .closeListen = plugin_closeListen,
    .getDeviceMr = NULL,
    .irecvConsumed = NULL,
};
