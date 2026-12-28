# umt

A lean RDMA verbs transport, NCCL external network plugin, and CUDA/RDMA microbenchmark suite for unified-memory accelerator SoCs, developed and measured on back-to-back NVIDIA DGX Spark (GB10, 128 GB unified LPDDR, 200 GbE RoCE CX-7) nodes.

## Overview

Unified-memory SoCs share one physical memory system across CPU, GPU, and I/O agents, yet ordinary CUDA allocations (`cudaMalloc` and `cudaMallocManaged`) fail `ibv_reg_mr` with `EFAULT` when GPUDirect RDMA / `peermem` is absent. Only host-typed allocations (pinned host memory and standard `malloc` registered via `cudaHostRegister`) are NIC-registrable, while remaining GPU-accessible over the coherent interconnect.

`umt` provides:
- **Core RC-QP verbs transport (`src/umt_core.c`, `src/umt.h`):** Non-blocking TCP rendezvous, multi-engine protection-domain management (`UMT_PORTS`), 64 KB scatter-gather chunking, busy-poll completion queues, framed hybrid RDMA+TCP messaging, and one-sided RDMA WRITE/READ with GPU-ready completion flags.
- **NCCL external network plugin (`src/net_plugin.c`, `src/nccl_abi.h`):** Implements `ncclNet` v6/v7 (`libnccl-net.so`, tested against NCCL 2.27.7) with a framed RDMA/TCP hybrid path that eliminates lazy-`irecv` deadlocks.
- **C/CUDA microbenchmark suite (`bench/`):**
  - `rw_pingpong.c`: RC-QP verbs vs. kernel TCP ping-pong RTT and one-sided/bilateral bandwidth sweep (8 B to 1 GiB).
  - `kv_bench.c`: Single- and dual-engine one-sided KV transfer benchmark (push/pull, pattern-fenced verification, remote CPU idle measurement, and completion mailbox latency).
  - `core_test.c`: Paired unit test for the `umt` core API over a live RoCE link.
  - `mem_ladder.c`: Local memory tier bandwidth vs. remote RDMA hop comparison.
  - `alloc_matrix.cu`: Allocation-accessibility matrix (`cudaMalloc`, `cudaMallocManaged`, pinned host, `cudaHostRegister`) testing `ibv_reg_mr`, GPU read/write rates, RDMA WRITE throughput, and concurrent GPU+NIC overlap.
  - `e2e_direct.cu`: Zero-staging produce-to-arrive pipeline (GPU writes directly into NIC-registered host memory with completion flags) vs. staged D2H+RDMA pipelines, plus decode-order consumption benchmarks.

## Key Measured Results (Back-to-Back DGX Spark GB10, 200 GbE RoCE)

- **Allocation accessibility (`alloc_matrix`):** `ibv_reg_mr` fails (`EFAULT`) on `cudaMalloc` and `cudaMallocManaged`; pinned host and `cudaHostRegister` register on both RDMA engines. GPU copy into `hostreg` sustains 165.4 GB/s (0.755x `cudaMalloc` at 219.1 GB/s) and supports concurrent GPU+NIC overlap on disjoint halves.
- **One-sided KV transfer (`kv_bench`):** 11.40 GB/s on one RDMA engine, 20.14 GB/s across two engines over one OSFP cable (95.0% remote CPU idle), and 22.22 GB/s across two cables; remote completion notification adds ~2.1 ms p50 on a 1.9 GB context move.
- **Zero-staging direct production (`e2e_direct`):** Pipelined direct production reaches 19.8 GB/s at 1.9 GB (matching the pre-filled registered-buffer floor) and 17.1 GB/s at 448 MiB (+28% over best staged at 13.3 GB/s).
- **NCCL plugin (`libnccl-net.so`):** Framed hybrid path delivers 10.65 GB/s on 1 GiB `all_reduce` (vs. 2.10 GB/s unframed), with zero measurable cross-plane interference when running concurrently with dual-engine KV push.

## Building

All targets compile inside a Linux or NGC PyTorch container with `libibverbs` (and `nvcc` for the two CUDA microbenchmarks). No root privileges are required at runtime when containers are launched with `--device=/dev/infiniband --cap-add=IPC_LOCK --ulimit memlock=-1`.

```bash
# Build core library, NCCL plugin, and C microbenchmarks
make

# Build CUDA microbenchmarks (alloc_matrix, e2e_direct)
make cuda
```

Container build example:

```bash
docker run --rm -v "$(pwd)":/work -w /work nvcr.io/nvidia/pytorch:25.09-py3 \
  make all cuda
```

## Runtime Configuration

Key environment variables recognized by `libumt_core.so` and `libnccl-net.so`:

| Variable | Purpose |
|---|---|
| `UMT_DEV` | Single RDMA device name (default: `rocep1s0f0`) |
| `UMT_GID_INDEX` | RoCE v2 GID index (`-1` for auto link-local detection) |
| `UMT_IFACE` | Network interface for TCP rendezvous |
| `UMT_IF_IP` | Explicit IPv4 override for NCCL plugin handles |
| `UMT_PORTS` | Multi-engine wiring spec: `dev:port:gid:iface;...` |
| `UMT_FRAME` | Enable framed hybrid RDMA+TCP protocol in NCCL plugin |
| `UMT_HYBRID_THRESH` | Payload size threshold (bytes) for inline RDMA vs. TCP stream |
| `UMT_STREAMS` | Parallel TCP streams for large-payload hybrid transfers |
| `UMT_QP_MAX_WR` / `UMT_CQ_SIZE` | Queue pair and completion queue depth overrides |
| `UMT_DEBUG` / `UMT_TRACE_API` | Verbose transport and plugin diagnostics |

To load the NCCL plugin, mount `libnccl-net.so` into the container library search path (`LD_LIBRARY_PATH`) so NCCL resolves it at initialization.

## Repository Layout

```text
src/
  umt.h            Core transport public API
  umt_core.c       RC-QP verbs transport, multi-engine PD, hybrid framing
  net_plugin.c     NCCL external network plugin (ncclNet v6/v7)
  nccl_abi.h       Minimal NCCL net plugin ABI definitions
bench/
  rw_pingpong.c    Verbs vs. TCP latency and bandwidth sweep
  kv_bench.c       One-sided single/dual-engine KV transfer bench
  core_test.c      Core API paired link test
  mem_ladder.c     Local memory tiers vs. remote RDMA hop
  alloc_matrix.cu  Allocation-accessibility and GPU+NIC overlap matrix
  e2e_direct.cu    Zero-staging produce-to-arrive vs. staged pipelines
Makefile
LICENSE
```

## License

MIT License. See [LICENSE](LICENSE).
