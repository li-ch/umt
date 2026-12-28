/*
 * umt.h — public API of the umt core: a lean rc-qp verbs transport for the
 * two-box DGX Spark RoCE link (one PD, per-endpoint QPs and CQs, rendezvous
 * over a TCP side channel, 64 KB chunking, host-bounce registration).
 *
 * umt core transport API. Not an NCCL-specific interface: both the
 * ncclNet plugin facade (net_plugin.c) and one-sided KV benches sit on it.
 */

#ifndef UMT_H_
#define UMT_H_

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UMT_CHUNK (64 * 1024)      /* scatter-gather chunk (64 KB scatter-gather chunk) */
#define UMT_SQ_BUDGET 64           /* WRs in flight per post burst */
#define UMT_INLINE_MAX 220

typedef struct umt_lsn umt_lsn_t;
typedef struct umt_ep umt_ep_t;
typedef struct umt_req umt_req_t;
typedef struct umt_mr umt_mr_t;

/* global device context; idempotent, process-wide. dev NULL -> rocep1s0f0,
 * gid -1 -> auto. Multi-port wiring (C1): set UMT_PORTS="dev:port:gid:iface;..."
 * (gid -1 = auto link-local per port; ports of one device share ctx/PD;
 * unset -> single legacy port = dev arg, verbs port 1, UMT_IFACE netdev). */
int umt_init(const char *dev, int gid_index);   /* 0 ok; <0 error */

/* connection: listen/connect rendezvous over TCP, then rc-qp over RoCE */
umt_lsn_t *umt_listen(int port);                /* port 0 -> ephemeral; fills *out_port */
umt_lsn_t *umt_listen_p(int port, int pidx);    /* multi-engine: accepted eps bind engine pidx */
int        umt_listen_port(const umt_lsn_t *l);
int        umt_port_count(void);                /* engines in the UMT_PORTS wiring table */
const char *umt_port_pcipath(int pidx);        /* sysfs PCI path (NCCL topo identity) */
umt_ep_t  *umt_connect(const char *ip, int port);   /* nonblocking state machine */
umt_ep_t  *umt_connect_p(const char *ip, int port, int pidx); /* engine-selecting */
umt_ep_t  *umt_accept(umt_lsn_t *l);                /* nonblocking state machine */
int        umt_ep_ready(const umt_ep_t *ep);        /* 1 when RC path is up */
int        umt_ep_progress(umt_ep_t *ep);           /* advance connect/accept; 0 ok */
void       umt_ep_close(umt_ep_t *ep);
void       umt_listen_close(umt_lsn_t *l);

/* memory registration (host memory; CPU bounce accepted in v1) */
umt_mr_t  *umt_reg_mr(void *buf, size_t len);
umt_mr_t  *umt_reg_mr_on(int pidx, void *buf, size_t len);  /* engine's own pd */
umt_mr_t  *umt_reg_mr_ep(umt_ep_t *ep, void *buf, size_t len); /* ep's engine pd */
void       umt_dereg_mr(umt_mr_t *m);
uint32_t   umt_mr_lkey(const umt_mr_t *m);
uint32_t   umt_mr_rkey(const umt_mr_t *m);

/* messaging: bilateral send/recv, tags are advisory (RC is ordered) */
umt_req_t *umt_isend(umt_ep_t *ep, void *buf, size_t len, uint32_t lkey);
umt_req_t *umt_irecv(umt_ep_t *ep, void *buf, size_t len, uint32_t lkey);
/* grouped recv over one endpoint (NCCL irecv n<=UMT_MAX_GROUP) */
#define UMT_MAX_GROUP 8
umt_req_t *umt_irecv_group(umt_ep_t *ep, int n, void **bufs, size_t *lens, uint32_t *lkeys);
/* hybrid transport (plugin size routing): large messages ride the
 * handshake socket as a nonblocking full-duplex TCP stream; per-ep FIFO
 * keeps concurrent requests byte-order safe; test() progresses them */
umt_req_t *umt_tcp_isend(umt_ep_t *ep, void *buf, size_t len);
umt_req_t *umt_tcp_irecv_group(umt_ep_t *ep, int n, void **bufs, size_t *lens);
/* frame protocol (the working hybrid): every message carries a 16-byte
 * header over the rc-qp; payloads <= UMT_HYBRID_THRESH ride inline in
 * the RDMA send, larger payloads ride the TCP stream behind an RDMA
 * notice. The receiver's ring of posted recv WRs emulates a socket
 * buffer (this also removes the lazy-irecv deadlock that pinned NCCL
 * to LL). One ordered event FIFO assembles both sources into posted
 * recvs; TCP segments read directly into user buffers (zero copy). */
umt_req_t *umt_frame_isend(umt_ep_t *ep, void *buf, size_t len);
umt_req_t *umt_frame_irecv_group(umt_ep_t *ep, int n, void **bufs,
                                 size_t *lens);
/* test: returns 1 done (and advances busy-poll with a yield budget), 0 not
 * done, <0 hard error. For group recvs, sizes[i] (if non-NULL) gets the
 * bytes landed in buffer i. */
int        umt_test(umt_req_t *r, int *done, size_t *sizes);

/* one-sided ops (kv library path): WRITE/READ over an established ep */
int umt_rdma_write(umt_ep_t *ep, uint64_t remote_addr, uint32_t remote_rkey,
                   void *local, size_t len, uint32_t lkey, uint32_t flags);
int umt_rdma_read(umt_ep_t *ep, void *local, size_t len, uint32_t lkey,
                  uint64_t remote_addr, uint32_t remote_rkey, uint32_t flags);
int umt_rdma_posted(umt_ep_t *ep);   /* outstanding one-sided ops */
int umt_rdma_poll(umt_ep_t *ep, int budget);  /* completions reaped; <0 error */

/* kv completion semantics: a flag WR posted after the payload WRs on the
 * same RC QP lands after them, so when the exporter observes the flag the
 * payload is already visible. Payload striped across multiple QPs: post the
 * flag only after ALL payload completions are reaped (per-QP ordering does
 * not span QPs). Convention: the exporter appends a UMT_KV_FLAG_BYTES slab
 * AFTER the payload range of the exported region and the writer posts the
 * per-transfer sequence number there. */
#define UMT_KV_FLAG_BYTES 64
int umt_kv_flag_post(umt_ep_t *ep, uint64_t flag_remote_addr,
                     uint32_t remote_rkey, uint64_t seq);
int umt_kv_flag_done(const volatile uint64_t *flag, uint64_t seq);   /* 1 when seen */

/* peer memory info (rkey/vaddr base) after connection */
uint32_t    umt_ep_peer_rkey(const umt_ep_t *ep);
uint64_t    umt_ep_peer_vaddr(const umt_ep_t *ep);

/* kv path: export a region for one-sided access by the peer; call during
 * connection setup (before umt_ep_ready) */
int         umt_ep_export(umt_ep_t *ep, umt_mr_t *m);

/* diagnostics */
const char *umt_errstr(int rc);
void        umt_log_set(void (*fn)(const char *fmt, ...));

#ifdef __cplusplus
}
#endif
#endif /* UMT_H_ */
