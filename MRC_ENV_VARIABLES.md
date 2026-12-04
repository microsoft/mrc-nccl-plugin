# MRC-Specific Environment Variables

These environment variables control MRC (Multi-Path Reliable Connection) behavior in the NCCL net plugin. They are set with the `NCCL_` prefix (e.g., `NCCL_MRC_TIMEOUT=20`).

## QP Transport Parameters

| Variable | Default | Range | Description |
|---|---|---|---|
| `NCCL_IB_MIN_RNR_TIMER` | 12 | 0–31 | Minimum delay before retrying after an RNR NAK. The default value of 12 corresponds to 0.64 ms. |
| `NCCL_MRC_TIMEOUT` | 20 | 0–24 | Local ACK timeout. The actual timeout is 1.024 × 2^value µs. Max value 24 gives ~17.17 s. |
| `NCCL_MRC_RETRY_CNT_LINEAR` | 7 | 0–7 | Linear (fixed-interval) retry limit for lost packets. Currently unsupported by vendor specific mrc.h |
| `NCCL_MRC_RETRY_CNT_EXP` | 25 | 0–25 | Exponential-backoff retry limit. A value of 25 means infinite retries. Currently unsupported by vendor specific mrc.h |
| `NCCL_MRC_QP_HINT_ENABLE` | 0 | 0–1 | Enables a hint for each MRC data/CTS QP on both send and receive connections. Set to 0 to skip all QP and CC hints. Ordinary verbs GPU-flush QPs never receive MRC hints. |
| `NCCL_MRC_MULTI_RECV_ENABLE` | 1 | 0–1 | Enables grouped receives of up to eight tags. Enabled by default. Set `NCCL_MRC_MULTI_RECV_ENABLE=0` to disable grouped receives. |
| `NCCL_MRC_PREPOST_RECEIVE_WORK_REQUESTS` | 1 | 0 or 1 | Set to 0 to disable preposting. Leave as 1 to enable preposting. |

## Memory Registration Parameters

| Variable | Default | Range | Description |
|---|---|---|---|
| `NCCL_IB_PCI_RELAXED_ORDERING` | 2 | 0–2 | Controls PCI relaxed ordering for memory registrations. 0 = disable, 1 = enable, 2 = enable when supported. Registrations requesting strict ordering remain strict. |

## Congestion Control Parameters

| Variable | Default | Range | Description |
|---|---|---|---|
| `NCCL_MRC_CC_INIT_RATE` | 0 | 0–1048576 | Initial congestion-control rate, passed unchanged to each QP. |
| `NCCL_MRC_CC_MIN_RATE` | 0 | 0-1048576 | Connection-wide minimum, divided (integer division) by the total negotiated QP count across all merged devices. |
| `NCCL_MRC_CC_MAX_RATE` | 0 | 0–1048576 | Maximum congestion-control rate, passed unchanged to each QP. |

The rebased plugin preserves the legacy version-1 CC payload: if any effective rate is nonzero, all three are packed into the hint's vendor configuration. If all are zero, the vendor configuration remains zero and provider CC defaults apply, but topology hints are still created when `NCCL_MRC_QP_HINT_ENABLE=1`.

Each hint advertises `num_qps_per_peer` equal to the connection's negotiated QP count and `num_send_peers=1`. It is attached during INIT and destroyed only after its QP. As in the legacy plugin, hint creation/attachment failures fail the connection; the requested configuration is not silently discarded. `NCCL_DEBUG=INFO` with the `NET` subsystem logs the effective rates. The rate units are provider-specific, not bits per second (the NVIDIA provider uses 1048576 for line rate).

## Rebased Plugin Diagnostics

- The initialization banner uses NCCL `INFO` logging once on global rank zero, identified from `OMPI_COMM_WORLD_RANK`, `PMI_RANK`, `PMIX_RANK`, `RANK`, or `SLURM_PROCID` (in that order). It respects `NCCL_DEBUG`/`NCCL_DEBUG_SUBSYS`. When no global rank is known, the optional banner is omitted rather than repeated on every process.

## Speed scaling

Since MRC-enabled VF is created from first PF, it inherits the speed of just the first PF. `NCCL_MRC_NUM_PLANES` scales the effective speed by the number of planes. Its default is 8.

## GIN Plugin Parameters

These apply to the GIN plugin (`libnccl-gin-mrc.so`).

| Variable | Default | Range | Description |
|---|---|---|---|
| `NCCL_GIN_MRC_RQ_DEPTH` | 1024 | ≥ SQ depth (rounded up to a power of two) | Receive WQEs per QP. Signals arrive as Write-with-Immediate and each consumes a receive WQE until the receive CQ is drained (by the plugin's progress thread) and the credit returned, so this absorbs bursts while the receiver catches up. Beyond it, senders wait in RNR retries. |
| `NCCL_GIN_MRC_MIN_RNR_TIMER` | 1 | 0–31 (IB encoding) | RNR NAK timer the receiver advertises while its receive queue is empty (`1` = 0.01 ms, `12` = 0.64 ms). Senders retry RNR indefinitely. |
| `NCCL_GIN_MRC_GET_WINDOW` | 4 | power of two, 1–256 (≤ RQ depth) | Maximum in-flight `get` requests per (GIN context, peer). Larger windows overlap more requests at the cost of receive-queue slots on both ends. Invalid values fail context creation. |
| `NCCL_GIN_MRC_GET_CPU_FALLBACK` | 1 | 0 or 1 | Serve `get` requests from the data owner's CPU when its GPU leaves them unserved (see [below](#get-over-mrc-receiver-driven-write)). Every rank must allow it; it is off when any rank disables it or its GPU lacks native host atomics (`cudaDevAttrHostNativeAtomicSupported`). Costs one more connected MRC QP per peer for each GIN connection of each device communicator. With `NCCL_DEBUG=INFO`, logged as `CPU get fallback on` or `off`, and at teardown as `served N gets from the CPU`. |
| `NCCL_GIN_MRC_GET_CPU_FALLBACK_US` | 100 | ≥ 1 | How long, in microseconds, a requester's pending `get` requests may go unserved before the owner's CPU takes them over. Lower rescues stalled gets sooner but takes more of them from a GPU that would have served them shortly; correctness does not depend on it. |
| `NCCL_GIN_MRC_DATA_DIRECT` | 1 | 0 or 1 | Register GIN windows over a NIC's Data Direct PCIe link when the GPU sits behind it (they share a PCI domain); other GPUs keep the C2C path on that NIC. The progress thread then delivers signals through GDRCopy forced-PCIe mappings that cannot overtake the data; this needs a GDRCopy with forced-PCIe support, else context creation fails and asks for `NCCL_GIN_MRC_DATA_DIRECT=0`. Independent of `NCCL_IB_DATA_DIRECT`, which also moves the NET plugin and NCCL's host RMA to Data Direct. With `NCCL_DEBUG=INFO`, the choice is logged per NIC as `Data Direct on` or `off`. |
| `NCCL_GIN_MRC_SELF_LOOP` | 1 | 0 or 1 | GIN operations to the local rank (the GIN API allows `peer` to be the caller, and GIN barriers fenced with `ncclGinFenceLevel::Put`, the default, signal it) go out on the QP to the local rank. An MRC QP cannot target itself, so that QP is connected to a loopback responder QP per context whose receive queue takes the self signals. `0` skips the responders and leaves the QP to the local rank unconnected, saving two connected QPs per GIN context; a put, signal or `get` to the local rank then prints an error and traps. Use it only when kernels send local traffic over LSA and their GIN barriers use `ncclGinFenceLevel::None`. With `NCCL_DEBUG=INFO`, the choice is logged as `self loop on` or `off`. |

### `get` over MRC (Receiver-Driven Write)

MRC has no RDMA Read, so the GIN `get` operation is implemented with Receiver-Driven Write (RDW):

1. The requester writes a 128 B descriptor (up to 4 sub-requests of at most 8 MiB each) into the data owner's request ring slot `requestId mod W` with an RDMA Write-with-Immediate. Its immediate adds 1 to the owner's request counter for this requester (a signal-map slot, delivered by the owner's CPU).
2. The data owner's GPU serves the requests its request counters announce from GIN device progress, in order. It validates the descriptor and checks that the source range lies inside a window registered on that rank. It then RDMA-writes the data back and finishes with a Write-with-Immediate to the requester's `OK` or error response id for this owner, on the same QP, whose value field carries the request's sequence number.
3. When requests from a peer stay unserved for `NCCL_GIN_MRC_GET_CPU_FALLBACK_US`, the owner's progress thread serves them instead, in order, with the same checks: it reads the descriptor through a GDRCopy mapping (over PCIe with Data Direct, so the read cannot overtake the descriptor) and posts the Writes and the response on its own MRC QP to the requester. The GPU and the CPU claim a requester's requests through a lock and a served count in host memory, so each request is served once.
4. MRC places those Writes before the response completes, so once a request's response arrives its data is visible. The requester's progress thread counts responses in request order, since the GPU's and the CPU's responses travel on different QPs, and publishes the `OK` and error counts of the requests answered so far. `flush` and `flushAsync` + `wait` wait for every outstanding `get` response.

Requests and GPU-served responses reuse the existing GIN QPs (and the signal delivery of the progress thread); the CPU fallback adds one MRC QP per peer for each GIN connection of each device communicator, driven by the existing progress thread. A `get` from the local rank is a local RDMA Write over the self loop (`NCCL_GIN_MRC_SELF_LOOP`) and needs no peer involvement.

**Progress:** the data owner's GPU serves a `get` request while it runs a kernel that drives GIN progress on the same context (any signal/counter read or wait, `flush`, a `wait` on a request, or a GIN barrier). With the CPU fallback (the default), the owner's CPU serves whatever the GPU leaves unserved past the threshold, so a `get` completes even when the owner runs no GIN kernel, runs other work, or has exited its kernel; it then takes the threshold plus a few microseconds more. With `NCCL_GIN_MRC_GET_CPU_FALLBACK=0`, keep peers in a GIN progress loop until all ranks' gets complete, for example by finishing with a GIN barrier after `flush`.

**Errors:** an error response is counted per peer. The timeout variants of `flush` and `wait` return `ncclRemoteError`; the non-timeout variants print the failure and trap. Recovering a failed QP by fencing and resetting it is not implemented yet.
