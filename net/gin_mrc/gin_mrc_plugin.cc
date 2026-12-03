/*************************************************************************
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * NCCL GIN plugin for MRC.
 *
 * Host side of the NCCL_NET_DEVICE_GIN_MRC_GDA backend: discovers MRC-capable
 * NICs, builds the RCX queue pairs, registers symmetric memory, and publishes
 * the GPU-resident context that NCCL's in-tree device code
 * (nccl_device/gin/mrc/gin_mrc.h) drives from CUDA kernels.
 *
 * Built on the DOCA SDK (MRC_HOME): the RCX QP type is a DOCA SDK feature.
 * MRC QPs speak RDMA Write and Write-with-Immediate only: signals arrive as
 * inbound Write-with-Immediate, so every QP has a receive queue; there are no
 * companion/atomic QPs, and Get is a Receiver-Driven Write served by the data
 * owner's device code.
 *
 * The receive queues are managed by the CPU: NCCL's device code is the
 * open-source DOCA GPUNetIO that NCCL embeds, given open-source device QPs
 * laid out from the DOCA SDK ones, and a progress thread of this plugin drains
 * the receive queues into the signal slots (mrc_cpu_rq.h). NCCL must be built
 * from the matching branch: it reports its device code layout as the backend
 * version (NCCL_GIN_MRC_VERSION, gin_mrc_dev.h).
 ************************************************************************/

#include <assert.h>
#include <endian.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

#include <doca_dev.h>
#include <doca_gpunetio.h>
#include <doca_rdma_bridge.h>
#include <doca_verbs.h>
#include <doca_verbs_bridge.h>

#include "transport/net_ib/common.h"

#include "gin/gin_v15.h"
#include "mrc_cpu_rq.h"
#include "mrc_qp.h"
#include "nccl_device/gin/mrc/gin_mrc_dev.h"

#define DOCACHECK(call) \
  do { \
    doca_error_t err = (doca_error_t)(call); \
    if (err != DOCA_SUCCESS) { \
      WARN("GIN/MRC : %s failed: %s", #call, doca_error_get_descr(err)); \
      return ncclSystemError; \
    } \
  } while (0)

#define DOCACHECKGOTO(call, RES, label) \
  do { \
    doca_error_t err = (doca_error_t)(call); \
    if (err != DOCA_SUCCESS) { \
      WARN("GIN/MRC : %s failed: %s", #call, doca_error_get_descr(err)); \
      RES = ncclSystemError; \
      goto label; \
    } \
  } while (0)

#define MAX_PCI_ADDRESS_LEN 32U

NCCL_PARAM(GinMrcQpDepth, "GIN_MRC_QP_DEPTH", 128);
// Receive WQEs per QP. Each inbound signal or RDW message consumes one until its drain returns it;
// senders wait in RNR retries beyond. 1024 by default, to absorb bursts while the progress thread
// catches up; never below the SQ depth.
NCCL_PARAM(GinMrcRqDepth, "GIN_MRC_RQ_DEPTH", 1024);
// RNR NAK timer the responder advertises (IB encoding; 1 = 0.01 ms, 12 = 0.64 ms).
NCCL_PARAM(GinMrcMinRnrTimer, "GIN_MRC_MIN_RNR_TIMER", 1);
NCCL_PARAM(GinMrcNicHandler, "GIN_MRC_NIC_HANDLER", 0);
NCCL_PARAM(GinMrcGidIndex, "IB_GID_INDEX", 3);
NCCL_PARAM(GinMrcTc, "GIN_MRC_TC", -1);
NCCL_PARAM(GinMrcSl, "GIN_MRC_SL", -1);
NCCL_PARAM(GinMrcTimeout, "IB_TIMEOUT", 20);
NCCL_PARAM(GinMrcRetryCnt, "IB_RETRY_CNT", 7);
NCCL_PARAM(GinMrcPkeyIndex, "IB_PKEY_INDEX", 0);
// In-flight RDW get requests per (context, peer); a power of two.
NCCL_PARAM(GinMrcGetWindow, "GIN_MRC_GET_WINDOW", 4);
// Register GIN windows over a NIC's Data Direct PCIe link when this GPU sits behind it. Independent
// of NCCL_IB_DATA_DIRECT, which also moves the NET plugin and NCCL's host RMA to Data Direct.
NCCL_PARAM(GinMrcDataDirect, "GIN_MRC_DATA_DIRECT", 1);
// Loop the QP to the local rank through a loopback responder QP per context (an MRC QP cannot
// target itself), so GIN puts, signals and gets to the local rank work. 0 leaves that QP
// unconnected: two fewer connected QPs per context, and self traffic traps on the device.
NCCL_PARAM(GinMrcSelfLoop, "GIN_MRC_SELF_LOOP", 1);
// The data owner's GPU serves RDW get requests only while it drives GIN progress. With the CPU
// fallback, the owner's progress thread serves requests that stayed unserved this many microseconds,
// over its own MRC QP to each peer, so a get completes even when the owner runs no GIN kernel.
NCCL_PARAM(GinMrcGetCpuFallback, "GIN_MRC_GET_CPU_FALLBACK", 1);
NCCL_PARAM(GinMrcGetCpuFallbackUs, "GIN_MRC_GET_CPU_FALLBACK_US", 100);

/* ── CUDA memory helpers ──────────────────────────────────────────── */

// GPU allocation via the VMM API. Needed (over cudaMalloc) so the buffer can be exported as a
// DMA-BUF for MR registration, which is the supported GPUDirect path on this fabric.
static ncclResult_t mrcCuMemAlloc(void** ptr, CUmemGenericAllocationHandle* handleOut, size_t size) {
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  CUmemGenericAllocationHandle handle;
  CUdeviceptr dptr = 0;
  size_t granularity = 0;
  int cudaDev = 0;

  CUDACHECK(cudaGetDevice(&cudaDev));
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = cudaDev;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  // Lets GDRCopy pin the allocation, which CPU RQ signal delivery needs for its CPU mapping.
  prop.allocFlags.gpuDirectRDMACapable = 1;

  if (cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS)
    return ncclSystemError;
  size = ROUNDUP(size, granularity);

  if (cuMemCreate(&handle, size, &prop, 0) != CUDA_SUCCESS) return ncclSystemError;
  if (cuMemAddressReserve(&dptr, size, granularity, 0, 0) != CUDA_SUCCESS) goto fail_release;
  if (cuMemMap(dptr, size, 0, handle, 0) != CUDA_SUCCESS) goto fail_free_addr;

  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = cudaDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (cuMemSetAccess(dptr, size, &accessDesc, 1) != CUDA_SUCCESS) goto fail_unmap;

  CUDACHECK(cudaMemset((void*)dptr, 0, size));
  *ptr = (void*)dptr;
  *handleOut = handle;
  return ncclSuccess;

fail_unmap:
  cuMemUnmap(dptr, size);
fail_free_addr:
  cuMemAddressFree(dptr, size);
fail_release:
  cuMemRelease(handle);
  WARN("GIN/MRC : GPU memory allocation of %zu bytes failed", size);
  return ncclSystemError;
}

static ncclResult_t mrcCuMemFree(void* ptr) {
  if (ptr == nullptr) return ncclSuccess;
  CUdeviceptr dptr = (CUdeviceptr)ptr;
  CUmemGenericAllocationHandle handle;
  size_t size = 0;
  if (cuMemRetainAllocationHandle(&handle, ptr) != CUDA_SUCCESS) return ncclSuccess;
  cuMemRelease(handle);
  if (cuMemGetAddressRange(NULL, &size, dptr) != CUDA_SUCCESS) return ncclSystemError;
  cuMemUnmap(dptr, size);
  cuMemRelease(handle);
  cuMemAddressFree(dptr, size);
  return ncclSuccess;
}

// Paired host staging + GPU buffer. The host copy is filled during setup and pushed once.
template <typename T>
struct MrcHostGpuBuf {
  T* host = nullptr;
  T* gpu = nullptr;
  CUmemGenericAllocationHandle handle = 0;
  size_t count = 0;

  ncclResult_t allocate(size_t n) {
    count = n;
    host = (T*)calloc(n, sizeof(T));
    if (host == nullptr) return ncclSystemError;
    NCCLCHECK(mrcCuMemAlloc((void**)&gpu, &handle, n * sizeof(T)));
    return ncclSuccess;
  }
  ncclResult_t push() {
    CUDACHECK(cudaMemcpy(gpu, host, count * sizeof(T), cudaMemcpyHostToDevice));
    return ncclSuccess;
  }
  ncclResult_t free_() {
    if (host) {
      free(host);
      host = nullptr;
    }
    if (gpu) {
      NCCLCHECK(mrcCuMemFree(gpu));
      gpu = nullptr;
    }
    return ncclSuccess;
  }
};

/* ── Memory registration ──────────────────────────────────────────── */

static ncclResult_t mrcRegMrDmaBuf(struct ibv_mr** mr, struct ibv_pd* pd, void* addr, size_t length, int access) {
  int dmabufFd = -1;
  size_t pageSize = sysconf(_SC_PAGESIZE);
  size_t alignedSize = ROUNDUP(length, pageSize);

  if (cuMemGetHandleForAddressRange((void*)&dmabufFd, (CUdeviceptr)addr, alignedSize,
                                    CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) != CUDA_SUCCESS)
    return ncclSystemError;

  ncclResult_t status = wrap_ibv_reg_dmabuf_mr(mr, pd, 0, alignedSize, 0, dmabufFd, access);
  close(dmabufFd);
  return status;
}

// Data Direct registration: the NIC reaches the buffer over its direct PCIe link to the GPU
// instead of through the CPU (C2C). Fails quietly so callers can fall back.
static ncclResult_t mrcRegMrDataDirect(struct ibv_mr** mr, struct ibv_pd* pd, void* addr, size_t length, int access) {
  int dmabufFd = -1;
  size_t alignedSize = ROUNDUP(length, (size_t)sysconf(_SC_PAGESIZE));
  if (cuMemGetHandleForAddressRange((void*)&dmabufFd, (CUdeviceptr)addr, alignedSize,
                                    CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                    CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE) != CUDA_SUCCESS)
    return ncclSystemError;
  *mr = wrap_direct_mlx5dv_reg_dmabuf_mr(pd, 0, alignedSize, 0, dmabufFd, access,
                                         MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT);
  close(dmabufFd);
  return *mr ? ncclSuccess : ncclSystemError;
}

static ncclResult_t mrcRegMr(struct ibv_mr** mr, struct ibv_pd* pd, void* addr, size_t length, int access,
                             bool forceStrictOrdering = false, bool dataDirect = false) {
  if (!forceStrictOrdering && ncclIbRelaxedOrderingEnabled) access |= IBV_ACCESS_RELAXED_ORDERING;
  if (dataDirect && mrcRegMrDataDirect(mr, pd, addr, length, access) == ncclSuccess) return ncclSuccess;
  if (mrcRegMrDmaBuf(mr, pd, addr, length, access) == ncclSuccess) return ncclSuccess;
  NCCLCHECK(wrap_ibv_reg_mr_iova2(mr, pd, addr, length, 0, access));
  return ncclSuccess;
}

// GPU-resident table of uint64 slots (signals or counters) shared by all contexts of a
// connection, registered once and its rkey shared with every peer.
struct MrcGlobalTable {
  uint64_t* gpu = nullptr;
  CUmemGenericAllocationHandle handle = 0;
  struct ibv_mr* mr = nullptr;
  unsigned int count = 0;
  unsigned int nextFree = 0;
  MrcHostGpuBuf<uint32_t> rkeys; // big-endian, one per peer

  ncclResult_t allocate(unsigned int n, int nranks) {
    count = n;
    nextFree = 0;
    if (n == 0) return ncclSuccess;
    NCCLCHECK(mrcCuMemAlloc((void**)&gpu, &handle, (size_t)n * sizeof(uint64_t)));
    NCCLCHECK(rkeys.allocate(nranks));
    return ncclSuccess;
  }
  ncclResult_t registerMr(struct ibv_pd* pd) {
    if (count == 0) return ncclSuccess;
    NCCLCHECK(mrcRegMr(&mr, pd, gpu, (size_t)count * sizeof(uint64_t),
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ,
                       /*forceStrictOrdering=*/true));
    return ncclSuccess;
  }
  ncclResult_t take(unsigned int n, unsigned int* outStart) {
    if (nextFree + n > count) {
      WARN("GIN/MRC : global table exhausted (%u requested, %u of %u used)", n, nextFree, count);
      return ncclInvalidUsage;
    }
    *outStart = nextFree;
    nextFree += n;
    return ncclSuccess;
  }
  ncclResult_t free_() {
    if (mr) {
      NCCLCHECK(wrap_ibv_dereg_mr(mr));
      mr = nullptr;
    }
    if (gpu) {
      NCCLCHECK(mrcCuMemFree(gpu));
      gpu = nullptr;
    }
    NCCLCHECK(rkeys.free_());
    return ncclSuccess;
  }
};

/* ── Collective comm: ring of sockets for setup-time exchanges ────── */

struct mrcGinHandle {
  union ncclSocketAddress connectAddr;
  uint64_t magic;
};
static_assert(sizeof(struct mrcGinHandle) <= NCCL_GIN_HANDLE_MAXSIZE, "mrcGinHandle too large");

struct mrcGinListenComm {
  int dev;
  struct ncclSocket sock;
};

struct mrcGinCollComm {
  int dev;
  int rank;
  int nranks;
  struct ncclSocket sendSock; // to rank+1
  struct ncclSocket recvSock; // from rank-1
  struct ibv_context* context;
  struct ibv_pd* pd;
  // This rank's registered windows, mirrored to the GPU so the RDW get server can validate a
  // request's source and translate its rkey into an lkey. Allocated on first use. The CPU fallback
  // reads the host copy under mrTableLock (never held across CUDA calls); mrTableUpdateLock
  // serializes host+GPU updates against each other.
  MrcHostGpuBuf<struct ncclGinMrcMrTable> mrTable;
  pthread_mutex_t mrTableLock;
  pthread_mutex_t mrTableUpdateLock;
  // Data Direct (NCCL_GIN_MRC_DATA_DIRECT, on by default for capable NICs): windows are registered
  // over the NIC's direct PCIe link. This 8-byte buffer, registered the same way, probes that the
  // NIC accepts Data Direct registrations; windows only use Data Direct when it succeeded. CPU RQ
  // signal delivery then writes through forced-PCIe mappings that cannot overtake the data.
  struct {
    void* addr;
    CUmemGenericAllocationHandle handle;
    struct ibv_mr* mr;
  } dd;
};

// ncclSocketAccept() memcpy's the listen socket, so the accepted socket inherits its async flag
// and can return before the handshake finishes. Drive both ends to Ready explicitly.
static ncclResult_t mrcGinSocketWaitReady(struct ncclSocket* sock) {
  int ready = 0;
  while (!ready) NCCLCHECK(ncclSocketReady(sock, &ready));
  return ncclSuccess;
}

// Ring allgather: rotate each rank's chunk around the ring nranks-1 times. Setup-path only,
// so simplicity beats bandwidth.
static ncclResult_t mrcGinAllGather(struct mrcGinCollComm* cComm, void* srcBuf, void* recvBuf, size_t len) {
  const int nranks = cComm->nranks;
  char* buf = (char*)recvBuf;
  int speer = cComm->rank;

  memcpy(buf + (size_t)speer * len, srcBuf, len);
  for (int i = 0; i < nranks - 1; i++) {
    int rpeer = (speer - 1 + nranks) % nranks;
    NCCLCHECK(ncclSocketSend(&cComm->sendSock, buf + (size_t)speer * len, (int)len));
    NCCLCHECK(ncclSocketRecv(&cComm->recvSock, buf + (size_t)rpeer * len, (int)len));
    speer = rpeer;
  }
  return ncclSuccess;
}

// All-to-all built on the allgather: every rank contributes nranks items and keeps the column
// addressed to it.
static ncclResult_t mrcGinAllToAll(struct mrcGinCollComm* cComm, void* srcBuf, void* recvBuf, size_t len) {
  const int nranks = cComm->nranks;
  ncclResult_t status = ncclSuccess;
  char* tmp = (char*)malloc((size_t)nranks * nranks * len);
  if (tmp == nullptr) return ncclSystemError;

  NCCLCHECKGOTO(mrcGinAllGather(cComm, srcBuf, tmp, (size_t)nranks * len), status, out);
  for (int i = 0; i < nranks; i++) {
    memcpy((char*)recvBuf + (size_t)i * len, tmp + ((size_t)i * nranks + cComm->rank) * len, len);
  }

out:
  free(tmp);
  return status;
}

/* ── Per-context state ────────────────────────────────────────────── */

struct mrcGinExchInfo {
  int lid;
  uint32_t qpn;
  struct doca_verbs_gid vgid;
  int rank;
  char hostname[HOST_NAME_MAX];
  char ibDevName[MAXNAMESIZE];
  int cudaId;
};

struct mrcGinMemHandle {
  int type;
  struct ibv_mr* mr;
  MrcHostGpuBuf<struct ncclGinMrcMemHandle> devHandle;
  MrcHostGpuBuf<uint32_t> rkeys;
};

// Requests from one (context, requester) pair waiting to be served: since when the served count
// last moved while requests were pending (0: nothing pending).
struct mrcGinRdwStall {
  uint64_t served;
  uint64_t sinceNs;
};

struct mrcGinContext {
  struct mrcGinCollComm* collComm;
  int cudaId;
  int rank;
  int nContexts;

  struct doca_gpu* gdev;
  // The NIC as the DOCA SDK sees it, imported from the connection's ibv_pd.
  struct doca_dev* netDev;
  struct doca_verbs_context* verbsCtx;
  struct doca_verbs_pd* verbsPd;
  struct doca_verbs_ah_attr* ah;
  struct ibv_device_attr devAttr;
  struct ibv_port_attr portAttr;
  union ibv_gid rgid;
  uint8_t portNum;
  int gidIndex;
  int pkeyIndex;
  char hostname[HOST_NAME_MAX];
  char ibDevName[MAXNAMESIZE];

  uint32_t qpSqSize;
  uint32_t qpRqSize;
  uint8_t minRnrTimer;
  struct mrcQp** qps; // [nQps]: [nContexts][nranks] per-peer QPs, then [nContexts] loopback responders if selfLoop
  int nQps;

  MrcGlobalTable* counters;
  MrcGlobalTable* signals;

  struct ncclGinMrcGPUContext* ctxStaging; // host mirror of the device array
  MrcHostGpuBuf<struct ncclGinMrcGPUContext> ctxBuf;

  struct ncclGinMrcPeerState* peers; // [nContexts * nranks]
  uint32_t* counterSlots;            // [nContexts * nranks * counterCap]
  uint32_t counterCap;

  // Signal delivery. Signal ids are per context (gin_mrc_dev.h): one progress thread
  // drains the receive queues of every context into that context's slice of the signal table,
  // through one GDRCopy mapping of the table.
  unsigned int signalTableSize; // NCCL_GIN_MRC_SIGNAL_TABLE_SIZE(nSignals, nranks)
  int nSignals;
  struct mrcCpuRqMap* signalMap;
  struct mrcCpuRqSignals* sigs;    // [nContexts]
  uint64_t* sigShadow;             // [nContexts * signalTableSize]
  std::vector<struct mrcCpuRq>* rqs; // [nContexts] receive queues delivering into sigs[i]
  uint64_t* signalBase;            // [nContexts * nSignals] reset baselines (GPU)
  bool dataDirect;
  pthread_t progressThread;
  bool progressStarted;
  std::atomic<bool> progressStop;
  std::atomic<int> progressError; // first fatal error (negative errno) of the receive path (0 = healthy)

  // RDW get: request rings, descriptor staging and response landing for every context
  // (layout in gin_mrc_dev.h), one zero-based MR whose rkey is shared with every peer.
  struct {
    void* addr;
    CUmemGenericAllocationHandle handle;
    struct ibv_mr* mr;
    size_t ctxStride;
    uint32_t window;
  } rdw;
  MrcHostGpuBuf<uint32_t> rdwRkeys; // [nranks], big-endian
  // [nContexts * nranks] RDW responses received from each server, put back in request order.
  struct mrcCpuRqRdwOrder* rdwOrder;

  // RDW get CPU fallback (NCCL_GIN_MRC_GET_CPU_FALLBACK): serves requests the GPU left unserved.
  struct {
    bool on;
    uint64_t thresholdNs;
    uint64_t scanNs, lastScanNs;
    struct ncclGinMrcRdwServe* serve;    // [nContexts * nranks] host memory, mapped to the GPU
    struct ncclGinMrcRdwServe* serveDev; // its device address
    struct mrcCpuRqMap* ringMap;         // CPU mapping of the RDW region (the request rings)
    struct mrc_cq* cq;                   // send and receive completions of every fallback QP
    struct mrc_qp** qps;                 // [nranks] to each peer's fallback QP; nullptr for self
    uint32_t sqDepth, rqDepth;
    uint32_t* sqUsed;                    // [nranks] send WQEs posted and not yet completed
    bool* qpFailed;                      // [nranks] fallback QP hit an unrecoverable error
    struct mrcGinRdwStall* stall;        // [nContexts * nranks]
    uint64_t served, takeovers;          // statistics
  } fb;

  ncclNetDeviceHandle_t* devHandle;
};

/* ── RDW get: registered-window table ─────────────────────────────── */

// The GPU may be serving gets while windows are (de)registered, so the table is never compacted
// or re-uploaded wholesale: a live entry is never moved, and each update is published by a final
// aligned 4-byte copy (an entry's rkey, or the count) once everything it exposes is in place.
// A removed entry is tombstoned with rkey 0 / size 0, which no lookup can match usefully.

static ncclResult_t mrcGinMrTableEnsureLocked(struct mrcGinCollComm* cComm) {
  if (cComm->mrTable.gpu) return ncclSuccess;
  MrcHostGpuBuf<struct ncclGinMrcMrTable> buf;
  NCCLCHECK(buf.allocate(1));
  ncclResult_t ret = buf.push();
  if (ret != ncclSuccess) {
    buf.free_();
    return ret;
  }
  pthread_mutex_lock(&cComm->mrTableLock);
  cComm->mrTable = buf;
  pthread_mutex_unlock(&cComm->mrTableLock);
  return ncclSuccess;
}

static ncclResult_t mrcGinMrTableEnsure(struct mrcGinCollComm* cComm) {
  pthread_mutex_lock(&cComm->mrTableUpdateLock);
  ncclResult_t ret = mrcGinMrTableEnsureLocked(cComm);
  pthread_mutex_unlock(&cComm->mrTableUpdateLock);
  return ret;
}

static ncclResult_t mrcGinMrTableCopy(struct mrcGinCollComm* cComm, const void* hostField, size_t bytes) {
  const size_t offset = (const char*)hostField - (const char*)cComm->mrTable.host;
  CUDACHECK(cudaMemcpy((char*)cComm->mrTable.gpu + offset, hostField, bytes, cudaMemcpyHostToDevice));
  return ncclSuccess;
}

static ncclResult_t mrcGinMrTableAdd(struct mrcGinCollComm* cComm, struct ibv_mr* mr, size_t size) {
  pthread_mutex_lock(&cComm->mrTableUpdateLock);
  ncclResult_t ret = mrcGinMrTableEnsureLocked(cComm);
  if (ret != ncclSuccess) {
    pthread_mutex_unlock(&cComm->mrTableUpdateLock);
    return ret;
  }
  struct ncclGinMrcMrTable* table = cComm->mrTable.host;
  uint32_t slot = 0;
  bool appended = false;
  // Hold mrTableLock only around the host-memory update, never across cudaMemcpy: the progress
  // thread takes mrTableLock to serve gets, and a default-stream cudaMemcpy waits for active GPU
  // kernels that may be waiting on the progress thread.
  pthread_mutex_lock(&cComm->mrTableLock);
  while (slot < table->count && table->entries[slot].rkey != 0) slot++;
  if (slot < NCCL_GIN_MRC_MR_TABLE_CAPACITY) {
    struct ncclGinMrcMrEntry* entry = &table->entries[slot];
    entry->lkey = htobe32(mr->lkey);
    entry->size = size;
    entry->rkey = htobe32(mr->rkey);
    if (slot == table->count) {
      table->count++;
      appended = true;
    }
  }
  pthread_mutex_unlock(&cComm->mrTableLock);

  if (slot == NCCL_GIN_MRC_MR_TABLE_CAPACITY) {
    WARN("GIN/MRC : registered-window table is full (%d entries); gets from this window will be rejected",
         NCCL_GIN_MRC_MR_TABLE_CAPACITY);
    pthread_mutex_unlock(&cComm->mrTableUpdateLock);
    return ncclSuccess;
  }

  struct ncclGinMrcMrEntry* entry = &table->entries[slot];
  if (!appended) {
    // Reusing a tombstone: lkey/size first, then the rkey that makes the entry matchable.
    NCCLCHECKGOTO(mrcGinMrTableCopy(cComm, &entry->lkey, sizeof(entry->lkey)), ret, out);
    NCCLCHECKGOTO(mrcGinMrTableCopy(cComm, &entry->size, sizeof(entry->size)), ret, out);
    NCCLCHECKGOTO(mrcGinMrTableCopy(cComm, &entry->rkey, sizeof(entry->rkey)), ret, out);
  } else {
    // Appending: the whole entry first, then the count that makes it visible.
    NCCLCHECKGOTO(mrcGinMrTableCopy(cComm, entry, sizeof(*entry)), ret, out);
    NCCLCHECKGOTO(mrcGinMrTableCopy(cComm, &table->count, sizeof(table->count)), ret, out);
  }
  INFO(NCCL_NET, "GIN/MRC : window rkey 0x%x (%zu bytes) registered for RDW get serving", mr->rkey, size);
out:
  pthread_mutex_unlock(&cComm->mrTableUpdateLock);
  return ret;
}

static ncclResult_t mrcGinMrTableRemove(struct mrcGinCollComm* cComm, struct ibv_mr* mr) {
  pthread_mutex_lock(&cComm->mrTableUpdateLock);
  ncclResult_t ret = ncclSuccess;
  struct ncclGinMrcMrTable* table = cComm->mrTable.host;
  if (table == nullptr) {
    pthread_mutex_unlock(&cComm->mrTableUpdateLock);
    return ncclSuccess;
  }
  const uint32_t rkey = htobe32(mr->rkey);
  struct ncclGinMrcMrEntry* found = nullptr;
  pthread_mutex_lock(&cComm->mrTableLock);
  for (uint32_t i = 0; i < table->count; i++) {
    struct ncclGinMrcMrEntry* entry = &table->entries[i];
    if (entry->rkey != rkey) continue;
    entry->rkey = 0;
    entry->size = 0;
    found = entry;
    break;
  }
  pthread_mutex_unlock(&cComm->mrTableLock);

  if (found != nullptr) {
    NCCLCHECKGOTO(mrcGinMrTableCopy(cComm, &found->rkey, sizeof(found->rkey)), ret, out);
    NCCLCHECKGOTO(mrcGinMrTableCopy(cComm, &found->size, sizeof(found->size)), ret, out);
  }
out:
  pthread_mutex_unlock(&cComm->mrTableUpdateLock);
  return ret;
}

/* ── QP setup ─────────────────────────────────────────────────────── */

static void mrcGinFillExchInfo(struct mrcGinExchInfo* info, struct mrcGinContext* ctx, struct mrcQp* qp) {
  memset(info, 0, sizeof(*info));
  info->lid = ctx->portAttr.lid;
  info->qpn = mrcQpNum(qp);
  memcpy(info->vgid.raw, ctx->rgid.raw, sizeof(union ibv_gid));
  info->rank = ctx->rank;
  info->cudaId = ctx->cudaId;
  snprintf(info->hostname, HOST_NAME_MAX, "%s", ctx->hostname);
  snprintf(info->ibDevName, MAXNAMESIZE, "%s", ctx->ibDevName);
}

static ncclResult_t mrcGinCreateAh(struct mrcGinContext* ctx, int sl, int tc, int gidIndex) {
  ncclResult_t status = ncclSuccess;

  DOCACHECK(doca_verbs_ah_attr_create(ctx->verbsCtx, &ctx->ah));

  if (ctx->portAttr.link_layer == IBV_LINK_LAYER_INFINIBAND) {
    DOCACHECKGOTO(doca_verbs_ah_attr_set_sl(ctx->ah, sl), status, fail);
  } else {
    // RoCE: use the IPv4 L3 addr type, matching the DOCA GPUNetIO verbs samples. Selecting IPv6
    // here produces a header the NIC silently drops, so remote writes never land.
    DOCACHECKGOTO(doca_verbs_ah_attr_set_traffic_class(ctx->ah, tc), status, fail);
    DOCACHECKGOTO(doca_verbs_ah_attr_set_addr_type(ctx->ah, DOCA_VERBS_ADDR_TYPE_IPv4), status, fail);
  }
  DOCACHECKGOTO(doca_verbs_ah_attr_set_sgid_index(ctx->ah, gidIndex), status, fail);
  DOCACHECKGOTO(doca_verbs_ah_attr_set_hop_limit(ctx->ah, 255), status, fail);
  return ncclSuccess;

fail:
  DOCACHECK(doca_verbs_ah_attr_destroy(ctx->ah));
  ctx->ah = nullptr;
  return status;
}

static ncclResult_t mrcGinConnectQp(struct mrcGinContext* ctx, struct mrcQp* qp, struct mrcGinExchInfo* peer) {
  ncclResult_t status = ncclSuccess;
  struct doca_verbs_qp_attr* attr = nullptr;

  DOCACHECK(doca_verbs_ah_attr_set_gid(ctx->ah, peer->vgid));
  DOCACHECK(doca_verbs_ah_attr_set_dlid(ctx->ah, peer->lid));
  DOCACHECK(doca_verbs_qp_attr_create(&attr));

  DOCACHECKGOTO(doca_verbs_qp_attr_set_path_mtu(attr, DOCA_MTU_SIZE_4K_BYTES), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_rq_psn(attr, 0), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_sq_psn(attr, 0), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_port_num(attr, ctx->portNum), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_ack_timeout(attr, ncclParamGinMrcTimeout()), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_retry_cnt(attr, ncclParamGinMrcRetryCnt()), status, fail);
  // Receive credits return asynchronously from the receive drain: retry RNR indefinitely while it
  // catches up instead of failing the QP.
  DOCACHECKGOTO(doca_verbs_qp_attr_set_rnr_retry(attr, 7), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_min_rnr_timer(attr, ctx->minRnrTimer), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_next_state(attr, DOCA_VERBS_QP_STATE_INIT), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_allow_remote_write(attr, 1), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_allow_remote_read(attr, 1), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_atomic_mode(attr, DOCA_VERBS_QP_ATOMIC_MODE_IB_SPEC), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_ah_attr(attr, ctx->ah), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_dest_qp_num(attr, peer->qpn), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_pkey_index(attr, ctx->pkeyIndex), status, fail);

  DOCACHECKGOTO(doca_verbs_qp_modify(mrcQpVerbs(qp), attr,
                                     DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE |
                                       DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_ATOMIC_MODE |
                                       DOCA_VERBS_QP_ATTR_PKEY_INDEX | DOCA_VERBS_QP_ATTR_PORT_NUM),
                status, fail);

  DOCACHECKGOTO(doca_verbs_qp_attr_set_max_dest_rd_atomic(attr, ctx->devAttr.max_qp_rd_atom), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_next_state(attr, DOCA_VERBS_QP_STATE_RTR), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_modify(mrcQpVerbs(qp), attr,
                                     DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_RQ_PSN |
                                       DOCA_VERBS_QP_ATTR_DEST_QP_NUM | DOCA_VERBS_QP_ATTR_PATH_MTU |
                                       DOCA_VERBS_QP_ATTR_AH_ATTR | DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER |
                                       DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC | DOCA_VERBS_QP_ATTR_ATOMIC_MODE),
                status, fail);

  DOCACHECKGOTO(doca_verbs_qp_attr_set_max_rd_atomic(attr, ctx->devAttr.max_qp_rd_atom), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_next_state(attr, DOCA_VERBS_QP_STATE_RTS), status, fail);
  DOCACHECKGOTO(doca_verbs_qp_modify(mrcQpVerbs(qp), attr,
                                     DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_SQ_PSN |
                                       DOCA_VERBS_QP_ATTR_ACK_TIMEOUT | DOCA_VERBS_QP_ATTR_RETRY_CNT |
                                       DOCA_VERBS_QP_ATTR_RNR_RETRY | DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC),
                status, fail);

  DOCACHECK(doca_verbs_qp_attr_destroy(attr));
  return ncclSuccess;

fail:
  WARN("GIN/MRC : failed to connect QP: local=%s/gpu%d/%s remote_rank=%d remote=%s/gpu%d/%s", ctx->hostname,
       ctx->cudaId, ctx->ibDevName, peer->rank, peer->hostname, peer->cudaId, peer->ibDevName);
  DOCACHECK(doca_verbs_qp_attr_destroy(attr));
  return status;
}

/* ── Plugin entry points ──────────────────────────────────────────── */

static ncclResult_t mrcGinInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  ncclMrcSetLogger(logFunction);
  NCCLCHECK(ncclIbInitDevices(logFunction, nullptr));

  // GIN needs GPUDirect RDMA; fail here rather than at connect time so NCCL can fall back to
  // another backend cleanly. Either registration path will do, and DMA-BUF is the common one
  // since GDAKI-style QPs cannot use nv_peer_mem.
  if (ncclIbGdrSupport() != ncclSuccess && ncclIbDmaBufSupport(0) != ncclSuccess) {
    INFO(NCCL_INIT | NCCL_NET, "GIN/MRC : neither peermem nor DMA-BUF is available, disabling MRC GIN");
    return ncclInternalError;
  }

  if (ctx) *ctx = nullptr;
  (void)commId;
  return ncclSuccess;
}

static ncclResult_t mrcGinDevices(int* ndev) {
  *ndev = ncclNMergedIbDevs;
  return ncclSuccess;
}

static ncclResult_t mrcGinGetGinProperties(ncclGinProperties_v15_t* ginProps) {
  // A signal is the immediate on the data write itself and rides the same QP, so ordered
  // delivery gives it the strong-signal guarantee.
  ginProps->supportsStrongSignals = true;
  // Reported as supported so callers that merely inherit ginVaSignalsRequired=true from
  // NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER are not rejected. A VA signal is not actually
  // representable -- the 32-bit immediate carries a signal index, not an address -- so the
  // device path asserts if one is ever issued (NCCL builds without -DNDEBUG, so it fires).
  // Notably NCCL's GIN symmetric kernels do use VA signals: set
  // NCCL_SYM_GIN_KERNELS_ENABLE=0 when a workload would engage them.
  ginProps->supportsVASignals = true;
  // Must match ncclGinApi_BarrierOptions<NCCL_NET_DEVICE_GIN_MRC_GDA> in NCCL's gin_mrc.h.
  ginProps->barrierOptions = NCCL_GIN_BARRIER_DEFAULT;
  return ncclSuccess;
}

extern int64_t ncclParamIbMergeVfs();

// With Data Direct, net_ib places a NIC at its data-direct PCIe function, which is local to one
// GPU only. GIN needs every GPU of a NIC pair to use both NICs (one connection per plane), so the
// GIN plugin reports the NIC's regular PCI path, normalized like net_ib does for other devices;
// mrcGinConnect still uses Data Direct when the GPU sits behind the data-direct function.
static const char* mrcGinTopoPciPath(int dev) {
  static std::mutex mutex;
  static char paths[MAX_IB_DEVS][PATH_MAX];
  std::lock_guard<std::mutex> lock(mutex);
  char* p = paths[dev];
  if (p[0] == '\0') {
    snprintf(p, PATH_MAX, "%s", ncclIbDevs[dev].fullPciPath);
    size_t len = strlen(p);
    if (len >= 4) {
      p[len - 1] = '0';
      if (ncclParamIbMergeVfs()) p[len - 3] = p[len - 4] = '0';
    }
  }
  return p;
}

// Whether to use Data Direct for windows on dev: the NIC has a data-direct PCIe function and the
// current GPU sits behind it (they share a PCI domain). Only that GPU reaches the NIC directly;
// the other GPU of the pair keeps the C2C path on this NIC.
static bool mrcGinUseDataDirect(int dev) {
  struct ncclIbDev* ibDev = ncclIbDevs + dev;
  if (!ncclParamGinMrcDataDirect() || ibDev->ibProvider != IB_PROVIDER_MLX5) return false;
  char ddPath[PATH_MAX] = "/sys";
  if (ibDev->capsProvider.mlx5.dataDirect) {
    snprintf(ddPath, sizeof(ddPath), "%s", ibDev->pciPath);
  } else if (wrap_mlx5dv_get_data_direct_sysfs_path(ibDev->context, ddPath + 4, sizeof(ddPath) - 4) != ncclSuccess) {
    return false;
  }
  int cudaDev, domain;
  if (cudaGetDevice(&cudaDev) != cudaSuccess ||
      cudaDeviceGetAttribute(&domain, cudaDevAttrPciDomainId, cudaDev) != cudaSuccess)
    return false;
  char prefix[64];
  snprintf(prefix, sizeof(prefix), "/sys/devices/pci%04x:", domain);
  if (strncmp(ddPath, prefix, strlen(prefix)) != 0) {
    INFO(NCCL_INIT | NCCL_NET, "GIN/MRC : GPU is not behind the Data Direct function of %s; using the C2C path",
         ibDev->devName);
    return false;
  }
  return true;
}

static ncclResult_t mrcGinGetProperties(int dev, ncclNetProperties_v12_t* props) {
  NCCLCHECK(ncclIbGetProperties(dev, props));
  if (ncclIbDevs[dev].capsProvider.mlx5.dataDirect && ncclIbDevs[dev].fullPciPath[0] != '\0')
    props->pciPath = (char*)mrcGinTopoPciPath(dev);

  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  // Keep railId/planeId from NCCL_IB_HCA (<dev>:<port>:<rail>:<plane>): NCCL requires the NET and GIN
  // plugins to agree for a device, and NCCL >= 2.32 orders each GPU's GIN connections by rail and
  // plane, so on multi-plane fabrics they keep connection i of every rank on the same plane.

  props->netDeviceType = (ncclNetDeviceType)NCCL_NET_DEVICE_GIN_MRC_GDA;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  return ncclSuccess;
}

static ncclResult_t mrcGinListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  struct mrcGinListenComm* comm = (struct mrcGinListenComm*)calloc(1, sizeof(*comm));
  struct mrcGinHandle* handle = (struct mrcGinHandle*)opaqueHandle;
  ncclResult_t ret = ncclSuccess;
  if (comm == nullptr) return ncclSystemError;

  static_assert(sizeof(struct mrcGinHandle) <= NCCL_NET_HANDLE_MAXSIZE, "mrcGinHandle exceeds handle size");
  memset(handle, 0, sizeof(*handle));
  handle->magic = NCCL_SOCKET_MAGIC;
  comm->dev = dev;

  NCCLCHECKGOTO(ncclSocketInit(&comm->sock, &ncclIbIfAddr, handle->magic, ncclSocketTypeNetIb, NULL, 1, 0), ret, fail);
  NCCLCHECKGOTO(ncclSocketListen(&comm->sock), ret, fail);
  NCCLCHECKGOTO(ncclSocketGetAddr(&comm->sock, &handle->connectAddr), ret, fail);

  *listenComm = comm;
  (void)ctx;
  return ncclSuccess;

fail:
  free(comm);
  return ret;
}

static ncclResult_t mrcGinConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                  void** collComm, volatile uint32_t* abortFlag) {
  struct mrcGinListenComm* lComm = (struct mrcGinListenComm*)listenComm;
  struct mrcGinCollComm* cComm = nullptr;
  ncclResult_t ret = ncclSuccess;
  int next = (rank + 1) % nranks;
  struct mrcGinHandle* nextHandle = (struct mrcGinHandle*)handles[next];
  struct ncclIbDev* ibDev = ncclIbDevs + lComm->dev;

  *collComm = nullptr;
  cComm = (struct mrcGinCollComm*)calloc(1, sizeof(*cComm));
  if (cComm == nullptr) return ncclSystemError;
  cComm->dev = lComm->dev;
  cComm->rank = rank;
  cComm->nranks = nranks;
  pthread_mutex_init(&cComm->mrTableLock, nullptr);
  pthread_mutex_init(&cComm->mrTableUpdateLock, nullptr);

  // Ring: connect forward, accept from behind. Both sides of every link are established by
  // some rank's connect(), so this completes without a separate barrier.
  NCCLCHECKGOTO(ncclSocketInit(&cComm->sendSock, &nextHandle->connectAddr, nextHandle->magic, ncclSocketTypeNetIb,
                               abortFlag, 0, 0),
                ret, fail);
  NCCLCHECKGOTO(ncclSocketConnect(&cComm->sendSock), ret, fail);
  NCCLCHECKGOTO(ncclSocketInit(&cComm->recvSock, NULL, NCCL_SOCKET_MAGIC, ncclSocketTypeUnknown, abortFlag, 0, 0),
                ret, fail);
  NCCLCHECKGOTO(ncclSocketAccept(&cComm->recvSock, &lComm->sock), ret, fail);
  NCCLCHECKGOTO(mrcGinSocketWaitReady(&cComm->sendSock), ret, fail);
  NCCLCHECKGOTO(mrcGinSocketWaitReady(&cComm->recvSock), ret, fail);

  {
    std::lock_guard<std::mutex> lock(ibDev->mutex);
    if (ibDev->pdRefs++ == 0) {
      ret = wrap_ibv_alloc_pd(&ibDev->pd, ibDev->context);
      if (ret != ncclSuccess) ibDev->pdRefs--;
    }
  }
  if (ret != ncclSuccess) goto fail;

  cComm->context = ibDev->context;
  cComm->pd = ibDev->pd;

  if (mrcGinUseDataDirect(cComm->dev)) {
    if (mrcCuMemAlloc(&cComm->dd.addr, &cComm->dd.handle, sizeof(uint64_t)) == ncclSuccess &&
        mrcRegMrDataDirect(&cComm->dd.mr, cComm->pd, cComm->dd.addr, sizeof(uint64_t),
                           IBV_ACCESS_LOCAL_WRITE) == ncclSuccess) {
      INFO(NCCL_INIT | NCCL_NET, "GIN/MRC : Data Direct enabled on %s", ibDev->devName);
    } else {
      INFO(NCCL_INIT | NCCL_NET, "GIN/MRC : Data Direct registration failed on %s; using the C2C path",
           ibDev->devName);
      cComm->dd.mr = nullptr;
    }
  }

  *collComm = cComm;
  (void)ctx;
  return ncclSuccess;

fail:
  ncclSocketClose(&cComm->sendSock, false);
  ncclSocketClose(&cComm->recvSock, false);
  pthread_mutex_destroy(&cComm->mrTableLock);
  pthread_mutex_destroy(&cComm->mrTableUpdateLock);
  free(cComm);
  return ret;
}

static ncclResult_t mrcGinCloseColl(void* collComm) {
  struct mrcGinCollComm* cComm = (struct mrcGinCollComm*)collComm;
  if (cComm == nullptr) return ncclSuccess;

  struct ncclIbDev* ibDev = ncclIbDevs + cComm->dev;
  {
    std::lock_guard<std::mutex> lock(ibDev->mutex);
    if (--ibDev->pdRefs == 0) {
      wrap_ibv_dealloc_pd(ibDev->pd);
      ibDev->pd = nullptr;
    }
  }

  NCCLCHECK(ncclSocketClose(&cComm->sendSock, false));
  NCCLCHECK(ncclSocketClose(&cComm->recvSock, false));
  NCCLCHECK(cComm->mrTable.free_());
  if (cComm->dd.mr) NCCLCHECK(wrap_ibv_dereg_mr(cComm->dd.mr));
  if (cComm->dd.addr) NCCLCHECK(mrcCuMemFree(cComm->dd.addr));
  pthread_mutex_destroy(&cComm->mrTableLock);
  pthread_mutex_destroy(&cComm->mrTableUpdateLock);
  free(cComm);
  return ncclSuccess;
}

static ncclResult_t mrcGinCloseListen(void* listenComm) {
  struct mrcGinListenComm* lComm = (struct mrcGinListenComm*)listenComm;
  if (lComm == nullptr) return ncclSuccess;
  NCCLCHECK(ncclSocketClose(&lComm->sock, false));
  free(lComm);
  return ncclSuccess;
}

static ncclResult_t mrcGinDestroyContext(void* ginCtx);

/* ── RDW get: CPU fallback ────────────────────────────────────────── */

// The data owner's GPU serves RDW requests from device progress, which runs only inside GIN calls.
// The progress thread watches every (context, requester) pair; when requests stayed unserved for
// NCCL_GIN_MRC_GET_CPU_FALLBACK_US it takes the pair's serve lock, shared with the GPU in host memory
// (ncclGinMrcRdwServe), and serves them itself: it reads each descriptor through a GDRCopy mapping of
// the request ring (over PCIe with Data Direct, so the read cannot overtake the NIC's write of the
// descriptor), validates it against the host copy of the MR table, and posts the data Writes and the
// response on its own libmrc QP to the requester. MRC places the Writes before the response
// completes, as on the GPU's QP. The requester's progress thread receives the response on its
// fallback QP and counts it with those the GPU sent, in request order (mrcCpuRqRdwResponse).

// Immediate of a response sent by the CPU fallback: [31] OK, [30:23] context, [22:0] request id.
static constexpr int kFbMaxContexts = 256;
static constexpr uint32_t kFbImmIdMask = (1u << 23) - 1;
static inline uint32_t mrcGinFbImm(int c, uint64_t id, bool ok) {
  return ((uint32_t)ok << 31) | ((uint32_t)c << 23) | ((uint32_t)id & kFbImmIdMask);
}
static constexpr uint64_t kFbRecvWrId = 1ull << 63; // receive wr_id: flag | peer; send: WQEs << 32 | peer
static constexpr uint32_t kFbSqDepth = 512;
// How long the CPU re-reads a request slot whose tag does not match yet before answering with an error.
static constexpr uint64_t kFbDescRetryNs = 100000;

static uint64_t mrcGinNowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void mrcGinFbFail(struct mrcGinContext* ctx, int err, const char* what, int status) {
  int healthy = 0;
  if (ctx->progressError.compare_exchange_strong(healthy, err))
    WARN("GIN/MRC : rank %d: RDW get CPU fallback %s failed (status %d); gets may not complete", ctx->rank, what,
         status);
}

static ncclResult_t mrcGinFbPostRecv(struct mrcGinContext* ctx, int peer, uint32_t n) {
  for (uint32_t i = 0; i < n; i++) {
    struct ibv_recv_wr wr, *bad = nullptr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = kFbRecvWrId | (uint64_t)peer;
    NCCLCHECK(wrap_mrc_post_recv(ctx->fb.qps[peer], &wr, &bad));
  }
  return ncclSuccess;
}

// INIT, RTR and RTS as the NET plugin brings up its MRC QPs (transport/net_ib/connect.cc).
static ncclResult_t mrcGinFbConnectQp(struct mrcGinContext* ctx, struct mrc_qp* qp, const struct mrcGinExchInfo* peer,
                                      uint32_t remoteQpn, int sl, int tc) {
  struct ibv_qp_attr a;
  struct mrc_qp_attr m;
  memset(&m, 0, sizeof(m));
  memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = ctx->pkeyIndex;
  a.port_num = ctx->portNum;
  a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  NCCLCHECK(wrap_mrc_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS, &m, 0));

  memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = ctx->portAttr.active_mtu;
  a.dest_qp_num = remoteQpn;
  a.rq_psn = 0;
  a.min_rnr_timer = ctx->minRnrTimer;
  a.ah_attr.port_num = ctx->portNum;
  a.ah_attr.sl = sl;
  if (ctx->portAttr.link_layer == IBV_LINK_LAYER_ETHERNET) {
    a.ah_attr.is_global = 1;
    memcpy(a.ah_attr.grh.dgid.raw, peer->vgid.raw, sizeof(a.ah_attr.grh.dgid.raw));
    a.ah_attr.grh.sgid_index = ctx->gidIndex;
    a.ah_attr.grh.hop_limit = 255;
    a.ah_attr.grh.traffic_class = tc;
  } else {
    a.ah_attr.dlid = peer->lid;
  }
  NCCLCHECK(wrap_mrc_modify_qp(qp, &a,
                               IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                 IBV_QP_MIN_RNR_TIMER,
                               &m, 0));

  memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_RTS;
  a.sq_psn = 0;
  a.timeout = (uint8_t)ncclParamGinMrcTimeout();
  a.retry_cnt = (uint8_t)ncclParamGinMrcRetryCnt();
  a.rnr_retry = 7;
  m.timeout = (uint8_t)ncclParamGinMrcTimeout();
  NCCLCHECK(wrap_mrc_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY,
                               &m, MRC_QP_TIMEOUT));
  return ncclSuccess;
}

// Collective: a rank's fallback QPs pair with its peers', so either every rank enables the fallback
// or none does. peerInfo[p] addresses peer p's NIC. Leaves ctx->fb.on false when disabled.
static ncclResult_t mrcGinFbSetup(struct mrcGinContext* ctx, const struct mrcGinExchInfo* peerInfo, int sl, int tc) {
  struct mrcGinCollComm* cComm = ctx->collComm;
  const int nranks = cComm->nranks, rank = cComm->rank, ncontexts = ctx->nContexts;
  const size_t npairs = (size_t)ncontexts * nranks;
  struct mrc_context* mrc = ncclIbDevs[cComm->dev].mrcContext;
  ncclResult_t status = ncclSuccess;
  uint32_t *localQpn = nullptr, *remoteQpn = nullptr;
  int* want = nullptr;
  int hostAtomics = 0, on = 1;

  // The GPU and the CPU take the same lock in host memory, which needs native host atomics.
  if (cudaDeviceGetAttribute(&hostAtomics, cudaDevAttrHostNativeAtomicSupported, ctx->cudaId) != cudaSuccess) {
    (void)cudaGetLastError();
    hostAtomics = 0;
  }
  const int mine = ncclParamGinMrcGetCpuFallback() != 0 && hostAtomics && mrc != nullptr &&
                   ncontexts <= kFbMaxContexts && nranks > 1;
  if (ncclParamGinMrcGetCpuFallback() != 0 && !mine && nranks > 1)
    INFO(NCCL_INIT | NCCL_NET,
         "GIN/MRC : rank %d cannot serve gets from the CPU (host native atomics %d, MRC context %s, %d contexts)",
         rank, hostAtomics, mrc ? "yes" : "no", ncontexts);
  want = (int*)calloc(nranks, sizeof(int));
  EQCHECKGOTO(want, nullptr, status, out);
  NCCLCHECKGOTO(mrcGinAllGather(cComm, (void*)&mine, want, sizeof(int)), status, out);
  for (int r = 0; r < nranks; r++) on &= want[r] != 0;
  if (!on) goto out;

  ctx->fb.thresholdNs = (uint64_t)std::max<int64_t>(1, ncclParamGinMrcGetCpuFallbackUs()) * 1000;
  ctx->fb.scanNs = std::min<uint64_t>(std::max<uint64_t>(ctx->fb.thresholdNs / 4, 1000), 25000);
  CUDACHECKGOTO(cudaHostAlloc((void**)&ctx->fb.serve, npairs * sizeof(struct ncclGinMrcRdwServe),
                              cudaHostAllocMapped | cudaHostAllocPortable),
                status, out);
  memset(ctx->fb.serve, 0, npairs * sizeof(struct ncclGinMrcRdwServe));
  CUDACHECKGOTO(cudaHostGetDevicePointer((void**)&ctx->fb.serveDev, ctx->fb.serve, 0), status, out);
  {
    int err = mrcCpuRqMapCreate(ctx->rdw.addr, (size_t)ncontexts * ctx->rdw.ctxStride, ctx->dataDirect,
                                &ctx->fb.ringMap);
    if (err != 0) {
      WARN("GIN/MRC : cannot map the RDW request rings for the CPU get fallback (%s); set "
           "NCCL_GIN_MRC_GET_CPU_FALLBACK=0",
           strerror(-err));
      status = ncclSystemError;
      goto out;
    }
  }

  // A requester has at most window requests in flight per context to this rank, so window x contexts
  // receives never need an RNR retry; fewer only slow the fallback down.
  ctx->fb.sqDepth = kFbSqDepth;
  ctx->fb.rqDepth = (uint32_t)std::min<size_t>(std::max<size_t>((size_t)ncontexts * ctx->rdw.window, 64), 512);
  {
    int cqe = (nranks - 1) * (int)(ctx->fb.sqDepth + ctx->fb.rqDepth);
    if (ctx->devAttr.max_cqe > 0 && cqe > ctx->devAttr.max_cqe) cqe = ctx->devAttr.max_cqe;
    NCCLCHECKGOTO(wrap_mrc_create_cq(&ctx->fb.cq, mrc, cqe, nullptr, nullptr, 0), status, out);
  }
  ctx->fb.qps = (struct mrc_qp**)calloc(nranks, sizeof(*ctx->fb.qps));
  ctx->fb.sqUsed = (uint32_t*)calloc(nranks, sizeof(uint32_t));
  ctx->fb.qpFailed = (bool*)calloc(nranks, sizeof(bool));
  ctx->fb.stall = (struct mrcGinRdwStall*)calloc(npairs, sizeof(*ctx->fb.stall));
  localQpn = (uint32_t*)calloc(nranks, sizeof(uint32_t));
  remoteQpn = (uint32_t*)calloc(nranks, sizeof(uint32_t));
  if (!ctx->fb.qps || !ctx->fb.sqUsed || !ctx->fb.qpFailed || !ctx->fb.stall || !localQpn || !remoteQpn) {
    status = ncclSystemError;
    goto out;
  }
  for (int p = 0; p < nranks; p++) {
    if (p == rank) continue;
    struct mrc_qp_init_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.send_cq = ctx->fb.cq;
    qa.recv_cq = ctx->fb.cq;
    qa.pd = cComm->pd; // the windows' PD: responses write into them with the requester's rkeys
    qa.cap.max_send_wr = ctx->fb.sqDepth;
    qa.cap.max_recv_wr = ctx->fb.rqDepth;
    qa.cap.max_send_sge = 1;
    qa.cap.max_recv_sge = 1;
    NCCLCHECKGOTO(wrap_mrc_create_qp(&ctx->fb.qps[p], mrc, &qa), status, out);
    NCCLCHECKGOTO(wrap_mrc_get_qpn(ctx->fb.qps[p], &localQpn[p]), status, out);
  }
  NCCLCHECKGOTO(mrcGinAllToAll(cComm, localQpn, remoteQpn, sizeof(uint32_t)), status, out);
  for (int p = 0; p < nranks; p++) {
    if (p == rank) continue;
    status = mrcGinFbConnectQp(ctx, ctx->fb.qps[p], &peerInfo[p], remoteQpn[p], sl, tc);
    if (status != ncclSuccess) {
      WARN("GIN/MRC : cannot connect the CPU get fallback QP to rank %d on %s; the NIC may be out of MRC QPs (set "
           "NCCL_GIN_MRC_GET_CPU_FALLBACK=0)",
           p, ctx->ibDevName);
      goto out;
    }
    NCCLCHECKGOTO(mrcGinFbPostRecv(ctx, p, ctx->fb.rqDepth), status, out);
  }
  ctx->fb.on = true;

out:
  free(want);
  free(localQpn);
  free(remoteQpn);
  return status;
}

static void mrcGinFbDestroy(struct mrcGinContext* ctx) {
  if (ctx->fb.on)
    INFO(NCCL_NET, "GIN/MRC : rank %d served %lu gets from the CPU (%lu takeovers)", ctx->rank,
         (unsigned long)ctx->fb.served, (unsigned long)ctx->fb.takeovers);
  if (ctx->fb.qps) {
    for (int p = 0; p < ctx->collComm->nranks; p++)
      if (ctx->fb.qps[p]) wrap_mrc_destroy_qp(ctx->fb.qps[p]);
    free(ctx->fb.qps);
  }
  if (ctx->fb.cq) wrap_mrc_destroy_cq(ctx->fb.cq);
  mrcCpuRqMapDestroy(ctx->fb.ringMap);
  if (ctx->fb.serve) cudaFreeHost(ctx->fb.serve);
  free(ctx->fb.sqUsed);
  free(ctx->fb.qpFailed);
  free(ctx->fb.stall);
  memset(&ctx->fb, 0, sizeof(ctx->fb));
}

// Same checks as the device's rdwLookupSource, on the host copy of the table (caller holds its lock).
static bool mrcGinFbLookupSource(const struct ncclGinMrcMrTable* table, uint32_t key, uint64_t off, uint32_t len,
                                 uint32_t* lkey) {
  if (table == nullptr) return false;
  const uint32_t n = std::min<uint32_t>(table->count, NCCL_GIN_MRC_MR_TABLE_CAPACITY);
  for (uint32_t i = 0; i < n; i++) {
    if (table->entries[i].rkey != key) continue;
    const uint64_t size = table->entries[i].size;
    if (off > size || len > size - off) return false;
    *lkey = be32toh(table->entries[i].lkey);
    return true;
  }
  return false;
}

// Serves request id from requester p of context c, as the device's rdwServe does. Returns false,
// posting nothing, when the fallback QP to the requester has no room for it.
static bool mrcGinFbServeOne(struct mrcGinContext* ctx, int c, int p, uint64_t id) {
  struct mrcGinCollComm* cComm = ctx->collComm;
  const uint32_t window = ctx->rdw.window;
  const size_t ctxOffset = (size_t)c * ctx->rdw.ctxStride;
  void* slotGpu = (uint8_t*)ctx->rdw.addr + ctxOffset +
                  ((size_t)p * window + (id & (window - 1))) * NCCL_GIN_MRC_RDW_DESC_BYTES;
  volatile uint64_t* slot = mrcCpuRqMapCpu(ctx->fb.ringMap, slotGpu);
  struct ncclGinMrcGetDesc desc;
  uint64_t* words = (uint64_t*)&desc;
  static_assert(sizeof(desc) == NCCL_GIN_MRC_RDW_DESC_BYTES, "RDW descriptor must be 128 B");

  // The slot was written before its request counter, so a mismatch is a corrupt request; re-read
  // for a while all the same before answering with an error, as the descriptor is the only check.
  const uint32_t tag = (uint32_t)id + 1;
  for (uint64_t start = 0;;) {
    for (size_t i = 0; i < sizeof(desc) / sizeof(uint64_t); i++) words[i] = slot[i];
    if (desc.tag == tag) break;
    const uint64_t now = mrcGinNowNs();
    if (start == 0) start = now;
    else if (now - start > kFbDescRetryNs) break;
  }

  bool ok = desc.tag == tag && desc.nsub > 0 && desc.nsub <= NCCL_GIN_MRC_RDW_MAX_SUBS;
  uint32_t lkeys[NCCL_GIN_MRC_RDW_MAX_SUBS];
  if (ok) {
    pthread_mutex_lock(&cComm->mrTableLock);
    for (uint32_t s = 0; s < desc.nsub && ok; s++) {
      const struct ncclGinMrcGetSub& sub = desc.sub[s];
      const uint64_t srcOff = ((uint64_t)sub.src_hi << 32) | sub.src_lo;
      ok = sub.len != 0 && sub.len <= NCCL_GIN_MRC_RDW_MAX_SUB_BYTES &&
           mrcGinFbLookupSource(cComm->mrTable.host, sub.src_key, srcOff, sub.len, &lkeys[s]);
    }
    pthread_mutex_unlock(&cComm->mrTableLock);
  }

  const uint32_t nwr = ok ? desc.nsub + 1 : 1;
  if (ctx->fb.sqUsed[p] + nwr > ctx->fb.sqDepth) return false;

  struct ibv_send_wr wrs[NCCL_GIN_MRC_RDW_MAX_SUBS + 1];
  struct ibv_sge sges[NCCL_GIN_MRC_RDW_MAX_SUBS];
  memset(wrs, 0, sizeof(wrs));
  uint32_t n = 0;
  if (ok) {
    for (; n < desc.nsub; n++) {
      const struct ncclGinMrcGetSub& sub = desc.sub[n];
      sges[n].addr = ((uint64_t)sub.src_hi << 32) | sub.src_lo; // zero-based MRs: offsets
      sges[n].length = sub.len;
      sges[n].lkey = lkeys[n];
      wrs[n].opcode = IBV_WR_RDMA_WRITE;
      wrs[n].sg_list = &sges[n];
      wrs[n].num_sge = 1;
      wrs[n].wr.rdma.remote_addr = ((uint64_t)sub.dst_hi << 32) | sub.dst_lo;
      wrs[n].wr.rdma.rkey = be32toh(sub.dst_key);
      wrs[n].wr_id = (uint32_t)p;
      wrs[n].next = &wrs[n + 1];
    }
  }
  // The response: a zero-length Write-with-Immediate naming the requester's RDW MR, as bareTarget.
  struct ibv_send_wr& r = wrs[n];
  r.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  r.num_sge = 0;
  r.imm_data = htobe32(mrcGinFbImm(c, id, ok));
  r.wr.rdma.remote_addr = ctxOffset;
  r.wr.rdma.rkey = be32toh(ctx->rdwRkeys.host[p]);
  r.send_flags = IBV_SEND_SIGNALED;
  r.wr_id = ((uint64_t)nwr << 32) | (uint32_t)p;
  struct ibv_send_wr* bad = nullptr;
  int rc = mrc_post_send(ctx->fb.qps[p], wrs, &bad);
  if (rc != 0) {
    const uint32_t posted = (bad != nullptr && bad >= wrs && bad <= wrs + n) ? (uint32_t)(bad - wrs) : 0;
    if (rc == ENOMEM && posted == 0) return false;
    mrcGinFbFail(ctx, -EIO, "post", rc);
    // If the data write chain failed, try sending an error response so the requester observes
    // ncclRemoteError instead of hanging for request id.
    if (ok && ctx->fb.sqUsed[p] + posted + 1 <= ctx->fb.sqDepth) {
      r.imm_data = htobe32(mrcGinFbImm(c, id, /*ok=*/false));
      r.wr_id = ((uint64_t)(posted + 1) << 32) | (uint32_t)p;
      struct ibv_send_wr* badErr = nullptr;
      if (mrc_post_send(ctx->fb.qps[p], &r, &badErr) == 0) {
        ctx->fb.sqUsed[p] += posted + 1;
        return true;
      }
    }
    ctx->fb.sqUsed[p] += posted;
    ctx->fb.qpFailed[p] = true;
    return false; // leave id unserved so the GPU QP can still answer it if device progress runs
  }
  ctx->fb.sqUsed[p] += nwr;
  return true;
}

// Delivers the responses received on the fallback QPs, reaps send completions, and serves the pairs
// whose requests stalled. Returns whether it did anything.
static bool mrcGinFbProgress(struct mrcGinContext* ctx) {
  if (!ctx->fb.on) return false;
  const int nranks = ctx->collComm->nranks, rank = ctx->rank;
  bool any = false, published = false;
  struct ibv_wc wcs[32];
  int n;
  while ((n = mrc_poll_cq(ctx->fb.cq, 32, wcs)) > 0) {
    any = true;
    for (int i = 0; i < n; i++) {
      const struct ibv_wc& wc = wcs[i];
      const bool recv = (wc.wr_id & kFbRecvWrId) != 0;
      const int peer = (int)(uint32_t)wc.wr_id;
      if (!recv) ctx->fb.sqUsed[peer] -= (uint32_t)(wc.wr_id >> 32);
      if (wc.status != IBV_WC_SUCCESS) {
        if (peer >= 0 && peer < nranks) ctx->fb.qpFailed[peer] = true;
        mrcGinFbFail(ctx, -EIO, recv ? "receive" : "send", wc.status);
        continue;
      }
      if (!recv) continue;
      const uint32_t imm = be32toh(wc.imm_data);
      const int c = (imm >> 23) & (kFbMaxContexts - 1);
      if (c < ctx->nContexts) mrcCpuRqRdwResponse(&ctx->sigs[c], peer, imm & kFbImmIdMask, (imm >> 31) != 0);
      published = true;
      if (mrcGinFbPostRecv(ctx, peer, 1) != ncclSuccess) mrcGinFbFail(ctx, -EIO, "receive repost", 0);
    }
  }
  if (n < 0) mrcGinFbFail(ctx, -EIO, "completion poll", n);
  // Like a receive-queue sweep's commit: push the slot stores out of the write-combining mapping.
  if (published) mrcCpuRqCommitFence(ctx->dataDirect);

  const uint64_t now = mrcGinNowNs();
  if (now - ctx->fb.lastScanNs < ctx->fb.scanNs) return any;
  ctx->fb.lastScanNs = now;
  for (int c = 0; c < ctx->nContexts; c++) {
    for (int p = 0; p < nranks; p++) {
      if (p == rank || ctx->fb.qpFailed[p]) continue;
      const size_t pair = (size_t)c * nranks + p;
      struct ncclGinMrcRdwServe* s = &ctx->fb.serve[pair];
      struct mrcGinRdwStall* st = &ctx->fb.stall[pair];
      const uint64_t arrived = ctx->sigs[c].shadow[ctx->nSignals + p];
      const uint64_t served = __atomic_load_n(&s->served, __ATOMIC_ACQUIRE);
      if (served == arrived) {
        st->sinceNs = 0;
        continue;
      }
      if (st->sinceNs == 0 || st->served != served) {
        st->served = served;
        st->sinceNs = now;
        continue;
      }
      if (now - st->sinceNs < ctx->fb.thresholdNs) continue;

      int32_t unlocked = NCCL_GIN_MRC_RDW_SERVE_FREE;
      if (!__atomic_compare_exchange_n(&s->lock, &unlocked, NCCL_GIN_MRC_RDW_SERVE_CPU, false, __ATOMIC_ACQUIRE,
                                       __ATOMIC_RELAXED))
        continue;
      const uint64_t first = __atomic_load_n(&s->served, __ATOMIC_RELAXED);
      uint64_t id = first;
      while (id < arrived && mrcGinFbServeOne(ctx, c, p, id)) id++;
      __atomic_store_n(&s->served, id, __ATOMIC_RELAXED);
      __atomic_store_n(&s->lock, NCCL_GIN_MRC_RDW_SERVE_FREE, __ATOMIC_RELEASE);
      if (id != first) {
        ctx->fb.takeovers++;
        ctx->fb.served += id - first;
        any = true;
      }
      // A full send queue left requests behind: retry them at the next scan rather than after another
      // threshold.
      st->served = id;
      st->sinceNs = id < arrived ? now - ctx->fb.thresholdNs : 0;
    }
  }
  return any;
}

/* ── Signal delivery: CPU-managed receive queues ──────────────────── */

// Drains every context's receive queues into that context's signal slots, then returns the consumed
// receive credits with one fenced doorbell-record commit per sweep (see mrcCpuRqPoll). An RQ error
// stops that RQ for good; it is latched for mrcGinQueryLastError.
static void* mrcGinProgressMain(void* arg) {
  struct mrcGinContext* ctx = (struct mrcGinContext*)arg;
  const int ncontexts = ctx->nContexts;
  std::vector<bool> dropLogged(ncontexts, false);
  while (!ctx->progressStop.load(std::memory_order_relaxed)) {
    bool any = false;
    for (int c = 0; c < ncontexts; c++) {
      for (struct mrcCpuRq& rq : ctx->rqs[c]) {
        bool progressed = false;
        struct mrcCpuRqError e;
        int err = mrcCpuRqPoll(&rq, &ctx->sigs[c], &progressed, &e);
        if (err != 0) {
          int healthy = 0;
          if (ctx->progressError.compare_exchange_strong(healthy, err))
            WARN("GIN/MRC : rank %d context %d: receive queue failed (CQE opcode %u, syndrome 0x%x, vendor syndrome "
                 "0x%x, hw syndrome 0x%x, WQE %u); its signals are lost",
                 ctx->rank, c, e.opcode, e.syndrome, e.vendorSyndrome, e.hwSyndrome, e.wqeCounter);
        }
        any |= progressed;
      }
      if (ctx->sigs[c].dropped != 0 && !dropLogged[c]) {
        dropLogged[c] = true;
        WARN("GIN/MRC : rank %d context %d: dropping undeliverable signal immediates (first 0x%x)", ctx->rank, c,
             ctx->sigs[c].droppedImm);
      }
    }
    if (any) {
      mrcCpuRqCommitFence(ctx->dataDirect);
      for (int c = 0; c < ncontexts; c++)
        for (struct mrcCpuRq& rq : ctx->rqs[c]) mrcCpuRqCommitDbr(&rq);
      mrcCpuRqCommitFence(ctx->dataDirect);
    }
    if (!mrcGinFbProgress(ctx) && !any) sched_yield();
  }
  return nullptr;
}

// Context c's delivery target: its slice of the signal table, holding the NCCL signals and the RDW
// counters (see gin_mrc_dev.h).
static void mrcGinSetupSignals(struct mrcGinContext* ctx, int c, uint64_t* slots) {
  struct mrcCpuRqSignals* sigs = &ctx->sigs[c];
  memset(sigs, 0, sizeof(*sigs));
  sigs->slots = mrcCpuRqMapCpu(ctx->signalMap, slots);
  sigs->shadow = ctx->sigShadow + (size_t)c * ctx->signalTableSize;
  sigs->nIds = ctx->signalTableSize;
  sigs->mcst = mrcCpuRqNeedsMcst(ctx->cudaId);
  sigs->strongFence = ctx->dataDirect;
  sigs->rdwRespBase = ctx->nSignals + ctx->collComm->nranks;
  sigs->rdwNRanks = ctx->collComm->nranks;
  sigs->rdwWindow = ctx->rdw.window;
  sigs->rdwOrder = ctx->rdwOrder + (size_t)c * ctx->collComm->nranks;
}

static ncclResult_t mrcGinCreateContext(void* collComm, ncclGinConfig_v15_t* config, void** outGinCtx,
                                        ncclNetDeviceHandle_v11_t** outDevHandle) {
  struct mrcGinCollComm* cComm = (struct mrcGinCollComm*)collComm;
  ncclResult_t status = ncclSuccess;

  const int rank = cComm->rank;
  const int nranks = cComm->nranks;
  const int ncontexts = config->nContexts;
  const int nCounters = config->nCounters;
  const int nSignals = config->nSignals;
  // Signals and RDW counters, each context's slice on its own 64 KiB GPU pages, the unit GDRCopy
  // maps.
  const unsigned int signalTableSize = NCCL_GIN_MRC_SIGNAL_TABLE_SIZE(nSignals, nranks);
  const unsigned int kSlotsPerPinPage = 65536 / sizeof(uint64_t);
  const unsigned int signalTableStride = ROUNDUP(signalTableSize, kSlotsPerPinPage);
  const int nqpsForComm = ncontexts * nranks;
  const bool selfLoop = ncclParamGinMrcSelfLoop() != 0;
  const int nqps = nqpsForComm + (selfLoop ? ncontexts : 0); // + one self-loop responder QP per context

  struct mrcGinContext* ctx = nullptr;
  ncclNetDeviceHandle_t* devHandle = nullptr;
  struct mrcGinExchInfo* localInfo = nullptr;
  struct mrcGinExchInfo* remoteInfo = nullptr;
  struct mrcQpDesc* qpDescs = nullptr;
  struct ncclGinMrcPeerState* peersHost = nullptr;
  struct mrcQpAttr qpAttr;
  char pciBusId[MAX_PCI_ADDRESS_LEN];
  int gidIndex = (int)ncclParamGinMrcGidIndex();
  const int tc = config->trafficClass != NCCL_NET_TRAFFIC_CLASS_UNDEF ? config->trafficClass :
                 ncclParamGinMrcTc() != -1                            ? (int)ncclParamGinMrcTc() :
                                                                        0;
  const int sl = ncclParamGinMrcSl() != -1 ? (int)ncclParamGinMrcSl() : 0;
  const int64_t getWindow = ncclParamGinMrcGetWindow();
  if (getWindow < 1 || getWindow > 256 || (getWindow & (getWindow - 1)) != 0) {
    WARN("GIN/MRC : invalid NCCL_GIN_MRC_GET_WINDOW=%ld (must be a power of two in [1, 256])", (long)getWindow);
    return ncclInvalidUsage;
  }
  if (config->backendVersion != NCCL_GIN_MRC_VERSION) {
    WARN("GIN/MRC : NCCL's MRC device code has layout version %d; this plugin implements %d, with CPU-managed receive "
         "queues. Build NCCL and this plugin from matching branches",
         config->backendVersion, NCCL_GIN_MRC_VERSION);
    return ncclInvalidUsage;
  }
  // Signal ids travel in the immediate, so a context's whole table must fit the id field.
  if (signalTableSize > mrcCpuRqMaxSignalIds()) {
    WARN("GIN/MRC : %d signals + %d RDW counters exceed the %u signal ids of a Write-with-Immediate", nSignals,
         3 * nranks, mrcCpuRqMaxSignalIds());
    return ncclInvalidUsage;
  }
  // config->peerArray is ignored: every rank connects a QP to every peer, which v15 allows, and
  // ranks stay indexed by the handles passed to connect().

  ctx = (struct mrcGinContext*)calloc(1, sizeof(*ctx));
  if (ctx == nullptr) return ncclSystemError;
  new (&ctx->progressStop) std::atomic<bool>(false);
  new (&ctx->progressError) std::atomic<int>(0);
  ctx->collComm = cComm;
  ctx->rank = rank;
  ctx->nContexts = ncontexts;
  ctx->nSignals = nSignals;
  ctx->signalTableSize = signalTableSize;
  ctx->dataDirect = cComm->dd.mr != nullptr;
  ctx->counters = new MrcGlobalTable();
  ctx->signals = new MrcGlobalTable();
  ctx->rqs = new std::vector<struct mrcCpuRq>[ncontexts];

  devHandle = (ncclNetDeviceHandle_t*)calloc(1, sizeof(*devHandle));
  EQCHECKGOTO(devHandle, nullptr, status, out);
  ctx->devHandle = devHandle;

  ctx->qps = (struct mrcQp**)calloc(nqps, sizeof(*ctx->qps));
  EQCHECKGOTO(ctx->qps, nullptr, status, out);
  ctx->nQps = nqps;
  ctx->ctxStaging = (struct ncclGinMrcGPUContext*)calloc(ncontexts, sizeof(*ctx->ctxStaging));
  EQCHECKGOTO(ctx->ctxStaging, nullptr, status, out);
  ctx->sigs = (struct mrcCpuRqSignals*)calloc(ncontexts, sizeof(*ctx->sigs));
  EQCHECKGOTO(ctx->sigs, nullptr, status, out);
  localInfo = (struct mrcGinExchInfo*)calloc(nranks, sizeof(*localInfo));
  EQCHECKGOTO(localInfo, nullptr, status, out);
  remoteInfo = (struct mrcGinExchInfo*)calloc((size_t)ncontexts * nranks, sizeof(*remoteInfo));
  EQCHECKGOTO(remoteInfo, nullptr, status, out);
  qpDescs = (struct mrcQpDesc*)calloc(nqps, sizeof(*qpDescs));
  EQCHECKGOTO(qpDescs, nullptr, status, out);

  gethostname(ctx->hostname, HOST_NAME_MAX);
  snprintf(ctx->ibDevName, MAXNAMESIZE, "%s", ncclIbDevs[cComm->dev].devName);

  CUDACHECKGOTO(cudaGetDevice(&ctx->cudaId), status, out);
  CUDACHECKGOTO(cudaDeviceGetPCIBusId(pciBusId, MAX_PCI_ADDRESS_LEN, ctx->cudaId), status, out);
  DOCACHECKGOTO(doca_gpu_create(pciBusId, &ctx->gdev), status, out);
  DOCACHECKGOTO(doca_rdma_bridge_open_dev_from_pd(cComm->pd, &ctx->netDev), status, out);
  DOCACHECKGOTO(
    doca_verbs_bridge_verbs_context_import(cComm->context, DOCA_VERBS_CONTEXT_CREATE_FLAGS_NONE, &ctx->verbsCtx),
    status, out);
  DOCACHECKGOTO(doca_verbs_bridge_verbs_pd_import(cComm->pd, &ctx->verbsPd), status, out);

  NCCLCHECKGOTO(wrap_ibv_query_device(cComm->context, &ctx->devAttr), status, out);
  ctx->portNum = ncclIbDevs[cComm->dev].portNum;
  NCCLCHECKGOTO(wrap_ibv_query_port(cComm->context, ctx->portNum, &ctx->portAttr), status, out);
  NCCLCHECKGOTO(wrap_ibv_query_gid(cComm->context, ctx->portNum, gidIndex, &ctx->rgid), status, out);
  ctx->gidIndex = gidIndex;
  ctx->pkeyIndex = (int)ncclParamGinMrcPkeyIndex();

  // The NIC writes no slot of the signal table (a bare signal is a zero-length Write-with-Immediate),
  // so it has no MR: the progress thread delivers every signal.
  NCCLCHECKGOTO(ctx->counters->allocate((unsigned)nCounters * ncontexts, nranks), status, out);
  NCCLCHECKGOTO(ctx->signals->allocate(signalTableStride * ncontexts, nranks), status, out);
  NCCLCHECKGOTO(ctx->counters->registerMr(cComm->pd), status, out);
  if (nSignals > 0) {
    CUDACHECKGOTO(cudaMalloc(&ctx->signalBase, (size_t)ncontexts * nSignals * sizeof(uint64_t)), status, out);
    CUDACHECKGOTO(cudaMemset(ctx->signalBase, 0, (size_t)ncontexts * nSignals * sizeof(uint64_t)), status, out);
  }
  // The progress thread writes the signal table through GDRCopy. With Data Direct the mapping goes
  // over the GPU's PCIe BAR, so a signal cannot overtake the data it follows.
  {
    int err = mrcCpuRqMapCreate(ctx->signals->gpu, (size_t)ctx->signals->count * sizeof(uint64_t), ctx->dataDirect,
                                &ctx->signalMap);
    if (err != 0) {
      if (err == -ENOTSUP)
        WARN("GIN/MRC : signal delivery over Data Direct needs GDRCopy forced-PCIe mappings, which this GDRCopy or GPU "
             "driver lacks; set NCCL_GIN_MRC_DATA_DIRECT=0");
      else
        WARN("GIN/MRC : cannot map the signal table for CPU signal delivery (%s); CPU RQ mode needs GDRCopy",
             err == -ENOSYS ? "GDRCopy unavailable" : strerror(-err));
      status = ncclSystemError;
      goto out;
    }
    ctx->sigShadow = (uint64_t*)calloc((size_t)ncontexts * signalTableSize, sizeof(uint64_t));
    EQCHECKGOTO(ctx->sigShadow, nullptr, status, out);
  }

  NCCLCHECKGOTO(mrcGinCreateAh(ctx, sl, tc, gidIndex), status, out);

  ctx->qpSqSize = config->queueDepth > 0 ? config->queueDepth : (uint32_t)ncclParamGinMrcQpDepth();
  ctx->qpRqSize = ncclParamGinMrcRqDepth() > 0 ? (uint32_t)ncclParamGinMrcRqDepth() : 1024;
  if (ctx->qpRqSize < ctx->qpSqSize) ctx->qpRqSize = ctx->qpSqSize;
  ctx->minRnrTimer = ncclParamGinMrcMinRnrTimer() >= 0 ? (uint8_t)ncclParamGinMrcMinRnrTimer() : 1;
  if ((uint32_t)getWindow > ctx->qpRqSize) {
    WARN("GIN/MRC : NCCL_GIN_MRC_GET_WINDOW=%ld exceeds the receive queue depth %u", (long)getWindow, ctx->qpRqSize);
    status = ncclInvalidUsage;
    goto out;
  }

  memset(&qpAttr, 0, sizeof(qpAttr));
  qpAttr.gpu_dev = ctx->gdev;
  qpAttr.dev = ctx->netDev;
  qpAttr.verbs_ctx = ctx->verbsCtx;
  qpAttr.verbs_pd = ctx->verbsPd;
  qpAttr.rcx = true;
  qpAttr.sq_nwqe = ctx->qpSqSize;
  qpAttr.rq_nwqe = ctx->qpRqSize;
  // The GPU must ring the doorbell directly; the CPU-proxy path cannot drive RCX. Force a GPU-SM
  // handler rather than AUTO, which could silently fall back to the proxy.
  // BlueFlame is 3 in the DOCA SDK and 6 in the open-source GPUNetIO numbering; anything else is DB.
  qpAttr.nic_handler = ncclParamGinMrcNicHandler() == MRC_QP_NIC_HANDLER_GPU_SM_BF || ncclParamGinMrcNicHandler() == 6
                         ? MRC_QP_NIC_HANDLER_GPU_SM_BF
                         : MRC_QP_NIC_HANDLER_GPU_SM_DB;

  for (int qpIdx = 0; qpIdx < nqps; qpIdx++) {
    DOCACHECKGOTO(mrcQpCreate(&qpAttr, &ctx->qps[qpIdx]), status, out);
  }
  for (int qpIdx = 0; qpIdx < nqps; qpIdx++) DOCACHECKGOTO(mrcQpDescribe(ctx->qps[qpIdx], &qpDescs[qpIdx]), status, out);

  // Exchange QP numbers, one round per context: rank r's entry of the all-to-all carries the QP
  // that r will use to talk to the receiving rank.
  for (int ctxIdx = 0; ctxIdx < ncontexts; ctxIdx++) {
    for (int peer = 0; peer < nranks; peer++) {
      mrcGinFillExchInfo(&localInfo[peer], ctx, ctx->qps[peer + ctxIdx * nranks]);
    }
    NCCLCHECKGOTO(mrcGinAllToAll(cComm, localInfo, &remoteInfo[(size_t)ctxIdx * nranks], sizeof(*localInfo)), status,
                  out);
  }

  {
    int nConnected = 0;
    for (int peer = 0; peer < nranks; peer++) {
      if (peer == rank) continue;
      for (int ctxIdx = 0; ctxIdx < ncontexts; ctxIdx++) {
        status = mrcGinConnectQp(ctx, ctx->qps[peer + ctxIdx * nranks], &remoteInfo[(size_t)ctxIdx * nranks + peer]);
        if (status != ncclSuccess) {
          // The firmware reports a generic bad-parameter error both when the peer NIC is on another
          // network plane and when this NIC hit its cap of connected MRC QPs (~3K, shared by every
          // process on it).
          WARN("GIN/MRC : QP connect failed after %d of %d QPs (%d contexts x %d peers) on %s. Check that "
               "NCCL_IB_HCA rail/plane IDs pair NICs on the same plane; at 0 QPs that is the likely cause, "
               "otherwise the NIC may have run out of MRC QPs (request fewer GIN contexts).",
               nConnected, nqpsForComm - ncontexts, ncontexts, nranks - 1, ctx->ibDevName);
          goto out;
        }
        nConnected++;
      }
    }
  }

  // Self traffic loops through a dedicated responder QP: an MRC QP cannot target itself, and the
  // responder's receive queue takes the Write-with-Immediate signals this rank sends itself.
  // Without the self loop the QP to the local rank stays unconnected.
  for (int ctxIdx = 0; selfLoop && ctxIdx < ncontexts; ctxIdx++) {
    struct mrcGinExchInfo self;
    mrcGinFillExchInfo(&self, ctx, ctx->qps[nqpsForComm + ctxIdx]);
    NCCLCHECKGOTO(mrcGinConnectQp(ctx, ctx->qps[rank + ctxIdx * nranks], &self), status, out);
    mrcGinFillExchInfo(&self, ctx, ctx->qps[rank + ctxIdx * nranks]);
    NCCLCHECKGOTO(mrcGinConnectQp(ctx, ctx->qps[nqpsForComm + ctxIdx], &self), status, out);
  }

  // RDW get buffer: every rank uses the same layout, so a context's region sits at the same
  // offset of every peer's zero-based RDW MR. With Data Direct it is registered like the windows, so
  // a request descriptor cannot be overtaken by the request counter the progress thread delivers.
  ctx->rdw.window = (uint32_t)getWindow;
  ctx->rdw.ctxStride = 2 * (size_t)nranks * ctx->rdw.window * NCCL_GIN_MRC_RDW_DESC_BYTES;
  NCCLCHECKGOTO(mrcCuMemAlloc(&ctx->rdw.addr, &ctx->rdw.handle, (size_t)ncontexts * ctx->rdw.ctxStride), status, out);
  NCCLCHECKGOTO(mrcRegMr(&ctx->rdw.mr, cComm->pd, ctx->rdw.addr, (size_t)ncontexts * ctx->rdw.ctxStride,
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE, /*forceStrictOrdering=*/true,
                         ctx->dataDirect),
                status, out);
  {
    uint32_t rdwRkey = htobe32(ctx->rdw.mr->rkey);
    NCCLCHECKGOTO(ctx->rdwRkeys.allocate(nranks), status, out);
    NCCLCHECKGOTO(mrcGinAllGather(cComm, &rdwRkey, ctx->rdwRkeys.host, sizeof(uint32_t)), status, out);
    NCCLCHECKGOTO(ctx->rdwRkeys.push(), status, out);
  }
  NCCLCHECKGOTO(mrcGinMrTableEnsure(cComm), status, out);
  ctx->rdwOrder = (struct mrcCpuRqRdwOrder*)calloc((size_t)ncontexts * nranks, sizeof(*ctx->rdwOrder));
  EQCHECKGOTO(ctx->rdwOrder, nullptr, status, out);
  // Context 0's exchange addresses every peer's NIC, which is all the fallback QPs need.
  NCCLCHECKGOTO(mrcGinFbSetup(ctx, remoteInfo, sl, tc), status, out);

  // Per-peer device state. Counter-drain slot tables are a power of two at least as large as the
  // SQ depth, so each outstanding WQE index maps to a unique slot.
  CUDACHECKGOTO(cudaMalloc(&ctx->peers, (size_t)ncontexts * nranks * sizeof(struct ncclGinMrcPeerState)), status, out);
  if (nCounters > 0) {
    ctx->counterCap = 1;
    while (ctx->counterCap < ctx->qpSqSize) ctx->counterCap <<= 1;
    size_t slotBytes = (size_t)ncontexts * nranks * ctx->counterCap * sizeof(uint32_t);
    CUDACHECKGOTO(cudaMalloc(&ctx->counterSlots, slotBytes), status, out);
    CUDACHECKGOTO(cudaMemset(ctx->counterSlots, 0, slotBytes), status, out);
  }
  peersHost = (struct ncclGinMrcPeerState*)calloc((size_t)ncontexts * nranks, sizeof(*peersHost));
  EQCHECKGOTO(peersHost, nullptr, status, out);
  for (size_t i = 0; i < (size_t)ncontexts * nranks; i++) {
    if (ctx->counterSlots == nullptr) continue;
    peersHost[i].counter_slots = ctx->counterSlots + i * ctx->counterCap;
    peersHost[i].sq_wqe_mask = ctx->counterCap - 1;
  }
  CUDACHECKGOTO(cudaMemcpy(ctx->peers, peersHost, (size_t)ncontexts * nranks * sizeof(*peersHost),
                           cudaMemcpyHostToDevice),
                status, out);

  NCCLCHECKGOTO(ctx->ctxBuf.allocate(ncontexts), status, out);

  for (int ctxIdx = 0; ctxIdx < ncontexts; ctxIdx++) {
    struct ncclGinMrcGPUContext* gpuCtx = &ctx->ctxStaging[ctxIdx];
    unsigned int start;

    // The open-source GPUNetIO device QP of each peer, over the send queue of its DOCA SDK QP.
    CUDACHECKGOTO((cudaError_t)mrcCpuRqExportQps(qpDescs + (size_t)ctxIdx * nranks, nranks, &gpuCtx->qps), status,
                  out);

    if (nCounters) {
      NCCLCHECKGOTO(ctx->counters->take(nCounters, &start), status, out);
      gpuCtx->counters = ctx->counters->gpu + start;
    }
    NCCLCHECKGOTO(ctx->signals->take(signalTableStride, &start), status, out);
    gpuCtx->signals = ctx->signals->gpu + start;
    gpuCtx->signal_base = ctx->signalBase ? ctx->signalBase + (size_t)ctxIdx * nSignals : nullptr;
    gpuCtx->rdw_signal_base = nSignals;
    mrcGinSetupSignals(ctx, ctxIdx, gpuCtx->signals);

    // Peers deliver into this context through their QP to us; our own traffic through the responder.
    for (int peer = 0; peer <= nranks; peer++) {
      if (peer == rank || (peer == nranks && !selfLoop)) continue;
      struct mrcCpuRq rq;
      mrcCpuRqInit(&rq, &qpDescs[peer < nranks ? ctxIdx * nranks + peer : nqpsForComm + ctxIdx]);
      ctx->rqs[ctxIdx].push_back(rq);
    }

    gpuCtx->peers = ctx->peers + (size_t)ctxIdx * nranks;
    gpuCtx->self_loop_off = !selfLoop;
    gpuCtx->mr_table = cComm->mrTable.gpu;
    gpuCtx->rdw_region = (uint8_t*)ctx->rdw.addr + (size_t)ctxIdx * ctx->rdw.ctxStride;
    gpuCtx->rdw_rkeys = ctx->rdwRkeys.gpu;
    gpuCtx->rdw_ctx_offset = (uint64_t)ctxIdx * ctx->rdw.ctxStride;
    gpuCtx->rdw_lkey = htobe32(ctx->rdw.mr->lkey);
    gpuCtx->rdw_window = ctx->rdw.window;
    gpuCtx->rdw_serve = ctx->fb.on ? ctx->fb.serveDev + (size_t)ctxIdx * nranks : nullptr;

    ctx->ctxBuf.host[ctxIdx] = *gpuCtx;
  }
  NCCLCHECKGOTO(ctx->ctxBuf.push(), status, out);

  if (pthread_create(&ctx->progressThread, nullptr, mrcGinProgressMain, ctx) != 0) {
    WARN("GIN/MRC : failed to start the receive-queue progress thread");
    status = ncclSystemError;
    goto out;
  }
  ctx->progressStarted = true;

  devHandle->netDeviceType = (ncclNetDeviceType)NCCL_NET_DEVICE_GIN_MRC_GDA;
  devHandle->netDeviceVersion = config->backendVersion;
  devHandle->handle = (void*)ctx->ctxBuf.gpu;
  devHandle->size = 0;
  devHandle->needsProxyProgress = 0;

  *outDevHandle = devHandle;
  *outGinCtx = ctx;

  INFO(NCCL_INIT | NCCL_NET,
       "GIN/MRC : rank %d created %d contexts over %d ranks on %s (CPU RQ, RQ depth %u, RDW get window %u, CPU get "
       "fallback %s after %lu us, Data Direct %s, self loop %s, %u signal ids per context)",
       rank, ncontexts, nranks, ctx->ibDevName, ctx->qpRqSize, ctx->rdw.window, ctx->fb.on ? "on" : "off",
       (unsigned long)(ctx->fb.thresholdNs / 1000), ctx->dataDirect ? "on" : "off", selfLoop ? "on" : "off",
       signalTableSize);

out:
  free(localInfo);
  free(remoteInfo);
  free(qpDescs);
  free(peersHost);
  if (status != ncclSuccess) mrcGinDestroyContext(ctx);
  return status;
}

static ncclResult_t mrcGinDestroyContext(void* ginCtx) {
  struct mrcGinContext* ctx = (struct mrcGinContext*)ginCtx;
  if (ctx == nullptr) return ncclSuccess;

  const int ncontexts = ctx->nContexts;

  // Delivery reads the signal slots and queues without locks, so it must stop before either goes away.
  if (ctx->progressStarted) {
    ctx->progressStop.store(true);
    pthread_join(ctx->progressThread, nullptr);
  }

  if (ctx->ctxStaging) {
    for (int ctxIdx = 0; ctxIdx < ncontexts; ctxIdx++) {
      mrcCpuRqFreeQps(ctx->ctxStaging[ctxIdx].qps);
      ctx->ctxStaging[ctxIdx].qps = nullptr;
    }
  }

  if (ctx->qps) {
    for (int qpIdx = 0; qpIdx < ctx->nQps; qpIdx++) mrcQpDestroy(ctx->qps[qpIdx]);
    free(ctx->qps);
  }
  // Unmaps the RDW region, so it goes before the region.
  mrcGinFbDestroy(ctx);
  for (int c = 0; ctx->sigs && c < ncontexts; c++)
    if (ctx->sigs[c].rdwBad != 0)
      WARN("GIN/MRC : rank %d context %d: dropped %lu RDW get responses outside the request window", ctx->rank, c,
           (unsigned long)ctx->sigs[c].rdwBad);
  free(ctx->rdwOrder);

  delete[] ctx->rqs;
  free(ctx->sigs);
  free(ctx->sigShadow);
  // Unpins the signal table, so it goes before the table.
  mrcCpuRqMapDestroy(ctx->signalMap);

  free(ctx->ctxStaging);
  ctx->ctxBuf.free_();

  if (ctx->counters) {
    ctx->counters->free_();
    delete ctx->counters;
  }
  if (ctx->signals) {
    ctx->signals->free_();
    delete ctx->signals;
  }
  if (ctx->signalBase) cudaFree(ctx->signalBase);

  if (ctx->peers) cudaFree(ctx->peers);
  if (ctx->counterSlots) cudaFree(ctx->counterSlots);

  if (ctx->rdw.mr) wrap_ibv_dereg_mr(ctx->rdw.mr);
  if (ctx->rdw.addr) mrcCuMemFree(ctx->rdw.addr);
  ctx->rdwRkeys.free_();

  if (ctx->ah) doca_verbs_ah_attr_destroy(ctx->ah);
  if (ctx->verbsPd) doca_verbs_pd_destroy(ctx->verbsPd);
  if (ctx->verbsCtx) doca_verbs_context_destroy(ctx->verbsCtx);
  if (ctx->netDev) doca_dev_close(ctx->netDev);
  if (ctx->gdev) doca_gpu_destroy(ctx->gdev);
  free(ctx->devHandle);

  free(ctx);
  return ncclSuccess;
}

static ncclResult_t mrcGinRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mrFlags, void** mhandle,
                                   void** ginHandle) {
  struct mrcGinCollComm* cComm = (struct mrcGinCollComm*)collComm;
  struct mrcGinMemHandle* mh = new mrcGinMemHandle();
  ncclResult_t status = ncclSuccess;
  uint32_t rkey;

  NCCLCHECKGOTO(mrcRegMr(&mh->mr, cComm->pd, data, size,
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ,
                         (mrFlags & NCCL_NET_MR_FLAG_FORCE_SO) != 0, /*dataDirect=*/cComm->dd.mr != nullptr),
                status, fail);

  rkey = htobe32(mh->mr->rkey);
  NCCLCHECKGOTO(mh->rkeys.allocate(cComm->nranks), status, fail);
  NCCLCHECKGOTO(mrcGinAllGather(cComm, &rkey, mh->rkeys.host, sizeof(uint32_t)), status, fail);
  NCCLCHECKGOTO(mh->rkeys.push(), status, fail);

  NCCLCHECKGOTO(mh->devHandle.allocate(1), status, fail);
  mh->devHandle.host->rkeys = mh->rkeys.gpu;
  mh->devHandle.host->lkey = htobe32(mh->mr->lkey);
  NCCLCHECKGOTO(mh->devHandle.push(), status, fail);
  NCCLCHECKGOTO(mrcGinMrTableAdd(cComm, mh->mr, size), status, fail);

  mh->type = type;
  *mhandle = mh;
  *ginHandle = mh->devHandle.gpu;
  return ncclSuccess;

fail:
  if (mh->mr) wrap_ibv_dereg_mr(mh->mr);
  mh->rkeys.free_();
  mh->devHandle.free_();
  delete mh;
  return status;
}

static ncclResult_t mrcGinRegMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                         uint64_t mrFlags, void** mhandle, void** ginHandle) {
  (void)offset;
  (void)fd;
  return mrcGinRegMrSym(collComm, data, size, type, mrFlags, mhandle, ginHandle);
}

static ncclResult_t mrcGinDeregMrSym(void* collComm, void* mhandle) {
  struct mrcGinMemHandle* mh = (struct mrcGinMemHandle*)mhandle;
  if (mh == nullptr) return ncclSuccess;

  NCCLCHECK(mrcGinMrTableRemove((struct mrcGinCollComm*)collComm, mh->mr));
  NCCLCHECK(wrap_ibv_dereg_mr(mh->mr));
  NCCLCHECK(mh->rkeys.free_());
  NCCLCHECK(mh->devHandle.free_());
  delete mh;
  return ncclSuccess;
}

// All doorbells are rung by the GPU, and the receive queues are drained by the plugin's own
// progress thread, so there is nothing for NCCL's proxy to advance.
static ncclResult_t mrcGinProgress(void* ginCtx) {
  (void)ginCtx;
  return ncclSuccess;
}

// Receive-queue errors are latched by the progress thread; send-side errors surface as CQ errors
// on the device side.
static ncclResult_t mrcGinQueryLastError(void* ginCtx, bool* hasError) {
  struct mrcGinContext* ctx = (struct mrcGinContext*)ginCtx;
  *hasError = ctx != nullptr && ctx->progressError.load(std::memory_order_relaxed) != 0;
  return ncclSuccess;
}

static ncclResult_t mrcGinFinalize(void* ctx) {
  (void)ctx;
  return ncclIbFinalizeDevices();
}

ncclGin_v15_t NCCL_GIN_PLUGIN_SYMBOL = {
  "MRC",
  mrcGinInit,
  mrcGinDevices,
  mrcGinGetGinProperties,
  mrcGinGetProperties,
  mrcGinListen,
  mrcGinConnect,
  mrcGinCreateContext,
  mrcGinRegMrSym,
  mrcGinRegMrSymDmaBuf,
  mrcGinDeregMrSym,
  mrcGinDestroyContext,
  mrcGinCloseColl,
  mrcGinCloseListen,
  mrcGinProgress,
  mrcGinQueryLastError,
  mrcGinFinalize,
};
