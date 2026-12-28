# umt Makefile — builds inside Linux / NGC PyTorch containers with libibverbs.
#
# Quick build (CPU / RDMA verbs targets):
#   make
#
# CUDA microbenchmarks (requires nvcc):
#   make cuda
#
# Example container invocation:
#   docker run --rm -v $(pwd):/work -w /work nvcr.io/nvidia/pytorch:25.09-py3 make all cuda

CC       ?= gcc
NVCC     ?= nvcc
CFLAGS   ?= -O2 -Wall -fPIC -std=gnu11 -Isrc
NVCCFLAGS ?= -O2 -std=c++14 -Isrc
IBLIBS   := -l:libibverbs.so.1 -lpthread -lm
BUILDDIR := build

CPU_TARGETS  := libumt_core.so libnccl-net.so rw_pingpong kv_bench core_test mem_ladder
CUDA_TARGETS := alloc_matrix e2e_direct

all: $(CPU_TARGETS)

cuda: $(CUDA_TARGETS)

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/umt_core.o: src/umt_core.c src/umt.h | $(BUILDDIR)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILDDIR)/net_plugin.o: src/net_plugin.c src/umt.h src/nccl_abi.h | $(BUILDDIR)
	$(CC) $(CFLAGS) -c -o $@ $<

libumt_core.so: $(BUILDDIR)/umt_core.o
	$(CC) -O2 -shared -o $@ $^ $(IBLIBS)

libnccl-net.so: $(BUILDDIR)/umt_core.o $(BUILDDIR)/net_plugin.o
	$(CC) -O2 -shared -o $@ $^ $(IBLIBS)

rw_pingpong: bench/rw_pingpong.c
	$(CC) $(CFLAGS) -o $@ $< $(IBLIBS)

kv_bench: bench/kv_bench.c $(BUILDDIR)/umt_core.o
	$(CC) $(CFLAGS) -o $@ $^ $(IBLIBS)

core_test: bench/core_test.c $(BUILDDIR)/umt_core.o
	$(CC) $(CFLAGS) -o $@ $^ $(IBLIBS)

mem_ladder: bench/mem_ladder.c $(BUILDDIR)/umt_core.o
	$(CC) $(CFLAGS) -o $@ $^ $(IBLIBS)

$(BUILDDIR)/alloc_matrix.o: bench/alloc_matrix.cu src/umt.h | $(BUILDDIR)
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

alloc_matrix: $(BUILDDIR)/alloc_matrix.o $(BUILDDIR)/umt_core.o
	$(NVCC) -O2 -o $@ $^ $(IBLIBS) -lcudart

$(BUILDDIR)/e2e_direct.o: bench/e2e_direct.cu src/umt.h | $(BUILDDIR)
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

e2e_direct: $(BUILDDIR)/e2e_direct.o $(BUILDDIR)/umt_core.o
	$(NVCC) -O2 -o $@ $^ $(IBLIBS) -lcudart -lpthread

clean:
	rm -rf $(BUILDDIR) $(CPU_TARGETS) $(CUDA_TARGETS)

.PHONY: all cuda clean
