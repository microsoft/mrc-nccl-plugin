/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * NCCL GIN plugin ABI v15. Must match src/include/plugin/gin/gin_v15.h in NCCL.
 ************************************************************************/

#ifndef GIN_V15_H_
#define GIN_V15_H_

#include "nccl_net.h"

#define NCCL_GIN_HANDLE_MAXSIZE 128

#define NCCL_GIN_SIGNAL_OP_INC 0x1
#define NCCL_GIN_SIGNAL_OP_ADD 0x2

typedef struct {
  bool supportsStrongSignals;
  bool supportsVASignals;
  // Barrier preference; see ncclGinBarrierOptions_t in nccl_device/net_device.h.
  ncclGinBarrierOptions_t barrierOptions;
} ncclGinProperties_v15_t;

typedef struct {
  int nSignals;
  int nCounters;
  int nContexts;
  int queueDepth;
  int trafficClass;
  int backendVersion;
  // Sorted list of peerArrayCount peers to connect to. Plugins may connect to only these peers; it is
  // still correct to connect to all peers. Ranks are always indexed by the handles passed to connect.
  int* peerArray;
  // Number of peers in peerArray. May be 0 if this rank requires no GIN connectivity.
  int peerArrayCount;
} ncclGinConfig_v15_t;

typedef struct {
  // Name of the GIN support (mainly for logs)
  const char* name;
  // Initialize the GIN support.
  ncclResult_t (*init)(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction);
  // Return the number of adapters capable of doing GIN operations.
  ncclResult_t (*devices)(int* ndev);
  // Get the GIN properties.
  ncclResult_t (*getGinProperties)(ncclGinProperties_v15_t* ginProps);
  // Get various device properties.
  ncclResult_t (*getProperties)(int dev, ncclNetProperties_v12_t* props);
  // Create a receiving object and provide a handle to connect to it.
  ncclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  // Create a group for GIN operations.
  ncclResult_t (*connect)(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                          volatile uint32_t* abortFlag);
  // Create device-side GIN context. devHandle will be passed to device code.
  ncclResult_t (*createContext)(void* collComm, ncclGinConfig_v15_t* config, void** ginCtx,
                                ncclNetDeviceHandle_v11_t** devHandle);
  // Collective memory registration
  ncclResult_t (*regMrSym)(void* collComm, void* data, size_t size, int type, uint64_t mrFlags, void** mhandle,
                           void** ginHandle);
  ncclResult_t (*regMrSymDmaBuf)(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                 uint64_t mrFlags, void** mhandle, void** ginHandle);
  ncclResult_t (*deregMrSym)(void* collComm, void* mhandle);
  // Close and free collective comm objects
  ncclResult_t (*destroyContext)(void* ginCtx);
  ncclResult_t (*closeColl)(void* collComm);
  ncclResult_t (*closeListen)(void* listenComm);

  // Progress function. Will be called if devHandle.needsProxyProgress=1.
  ncclResult_t (*ginProgress)(void* ginCtx);

  // Query the last error for the GIN support.
  ncclResult_t (*queryLastError)(void* ginCtx, bool* hasError);

  // Finalize the GIN support
  ncclResult_t (*finalize)(void* ctx);
} ncclGin_v15_t;

#define NCCL_GIN_PLUGIN_SYMBOL ncclGinPlugin_v15

#endif // end include guard
