# mrc-nccl-plugin

External NCCL plugins using MRC (Multi-Path Reliable Connection) as transport:

* **NET plugin** (`libnccl-net-mrc.so`) — host-initiated networking, NCCL NET plugin ABI v12. Reports
  the network name `MRC` and requires a NCCL runtime that supports v12; the legacy C sources are not
  part of this build.
* **GIN plugin** (`libnccl-gin-mrc.so`) — GPU-initiated networking, NCCL GIN plugin ABI v14. Provides the
  host half of NCCL's `NCCL_NET_DEVICE_GIN_MRC` backend; the device half ships inside NCCL as
  `nccl_device/gin/mrc/`.
* **Tuner plugin** (`libnccl-tuner-mrc.so`) — selects NCCL algorithms and protocols; see
  [Tuner plugin](#tuner-plugin).

`make` (or `make all`) builds every plugin. To build only some of them, use their make targets (for example, `make tuner`) or set `PLUGINS` to a space-separated list (for example, `make PLUGINS=tuner`). `make clean` removes the build output for all plugins.


## Requirements

* MRC
* CUDA
* OFED
* NCCL with NET v12 support (runtime)
* A C++17 compiler, Make, and Python 3 (build)
* DOCA (GPUNetIO + verbs), for the GIN plugin only

## Build

```bash
make net MRC_HOME=/path/to/mrc CUDA_HOME=/path/to/cuda
```
Debug build
```bash
make net MRC_HOME=/path/to/mrc CUDA_HOME=/path/to/cuda DEBUG=1
```

To supply `nccl.h` from a custom NCCL installation, add `NCCL_HOME=/path/to/nccl/build` to the make command. `nccl.h` will be included from `$(NCCL_HOME)/include`.

`make net` and `make gin` build a single plugin. The GIN plugin needs a CUDA architecture matching
the target GPU; override `NVCC_GENCODE` if it is not GB200 (`sm_100`).

`libnccl-net-mrc.so` and `libnccl-gin-mrc.so` are generated after building, with `mrc` as the suffix
of each plugin library.

### NCCL and application builds

The device half of the MRC GIN backend lives in NCCL and is opt-in, because it vendors a newer DOCA
device-header snapshot than the GDAKI backend and the two cannot coexist in one translation unit.
Build NCCL, and any application using the device API, with:

```bash
-DNCCL_GIN_MRC_ENABLE=1
```

This selects MRC and disables GDAKI. No DOCA include path or library is needed for either build --
only the MRC GIN plugin links DOCA.

## Run (NCCL)

NCCL loads external plugins via the `NCCL_NET_PLUGIN` environment variable. If `NCCL_NET_PLUGIN` is set as `libnccl-net-mrc.so` or just as the suffix `mrc`, add the folder containing the plugin library to your `LD_LIBRARY_PATH`. Instead, `NCCL_NET_PLUGIN` can be set to the absolute path, for e.g., `/path/to/libnccl-net-mrc.so`.

With `NCCL_DEBUG=INFO`, verify `Loaded net plugin MRC (v12)`, `Using network MRC`. For the version of mrc-nccl-plugin being used, look for `Initializing MRC plugin version` string. The plugin version and the git version will follow it. A `NET/Plugin` load error followed by `Using network IB` means NCCL fell back to its built-in transport; subsequent IB CQE errors do not establish a failure in the MRC data path. Setting `NCCL_NET=MRC` (and forwarding it to every rank) makes such fallback fail explicitly instead.

The GIN plugin is selected the same way through `NCCL_GIN_PLUGIN`:

```bash
export NCCL_GIN_PLUGIN=$PWD/libnccl-gin-mrc.so
```
or
```bash
export NCCL_GIN_PLUGIN=mrc
```

Add `NCCL_GIN_TYPE=6` to force NCCL to use the MRC GIN backend rather than picking another
available one. MRC GIN requires `NCCL_P2P_DISABLE=1`, since a GIN rank stride greater than one is
not supported.

GIN connection *i* of every rank must reach connection *i* of every peer. Starting with NCCL 2.32,
NCCL orders each GPU's GIN devices by the rail and plane IDs the plugin reports, and both plugins take
those IDs from `NCCL_IB_HCA` entries of the form `<dev>:<port>:<rail>:<plane>`. On fabrics where NICs
sit on disjoint planes, give NICs that share a GPU group the same rail and give each NIC its plane, for
example `NCCL_IB_HCA==mlx5_0:1:0:0,mlx5_1:1:0:1,mlx5_2:1:1:0,mlx5_3:1:1:1`. Without them, NCCL 2.32
may pair NICs on different planes and QP setup fails with `failed to connect QP`.

Each GIN context needs one MRC QP per peer, so a device communicator uses about
`ginContextCount / connections × (nRanks + 1)` QPs per rank on each NIC. MRC NICs cap the number of
connected QPs, and every process on the NIC shares the cap: about 3K per NIC was observed on Pilot.
When the cap is hit, the INIT->RTR transition fails with a firmware `BAD_PARAM_ERR` and the plugin logs
`QP connect failed after N of M QPs`. In that case, request fewer GIN contexts. A failure at 0 QPs
usually means the peer NIC is on another plane.

With Data Direct, a NIC is reachable over a direct PCIe link from one GPU only, so NCCL would give each
GPU a single, GPU-specific NIC. On fabrics where the two NICs of a GPU pair sit on different planes,
ranks would then be paired across planes. The GIN plugin therefore keeps reporting each NIC at its
regular PCI location, so every GPU still uses one connection per plane. It enables Data Direct per
connection, only on the NIC whose Data Direct function sits in front of the GPU
(`NCCL_GIN_MRC_DATA_DIRECT`, on by default). `NCCL_IB_DATA_DIRECT=1` would also move the NET plugin
and NCCL's host-RMA proxy to Data Direct, where they hit that plane mismatch, so keep it at 0 on such
fabrics.

## Tuner plugin

The tuner plugin selects NCCL algorithms and protocols from user-supplied CSV rules in `nccl_tuner.conf`, and falls back to a GB200F cost model where a validated profile applies (currently `rail_nop2p`; MNNVL jobs use NCCL's defaults). It needs no MRC, CUDA, or NCCL to build:

```bash
make tuner
```

This creates `libnccl-tuner-mrc.so`. To load it, set `NCCL_TUNER_PLUGIN=/path/to/libnccl-tuner-mrc.so`. See [tuner/README.md](tuner/README.md) for configuration, environment variables, and the test drivers (`make test-tuner`).
