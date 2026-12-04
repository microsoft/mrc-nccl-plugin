#!/bin/bash

# Point NCCL_HOME to your NCCL built from its mrc-gin-v2.32.7-cpu-rq branch. Both plugins are built
# on the DOCA SDK in MRC_HOME (default /opt/mellanox/doca).
NCCL_HOME=${NCCL_HOME:-$PWD/../nccl-RCX/build}
make clean
NCCL_HOME=$(realpath "$NCCL_HOME") make all
