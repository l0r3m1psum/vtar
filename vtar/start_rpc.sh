#!/bin/sh
# Starts the TVM C++ RPC server with the VTA runtime on the ZCU104 (built with
# build_runtime.sh). Must run as root (VTA uses /dev/mem and the CMA):
#   sudo sh vtar/start_rpc.sh
# The FPGA is programmed separately with python/vtar/exec/pynq_tools.py
# (run_vta_board.py does it over ssh).
set -e
V="$(cd "$(dirname "$0")/.." && pwd)"
B="$V/submodules/tvm/build"
export LD_LIBRARY_PATH="$B:$B/lib:$LD_LIBRARY_PATH"
# The server unpacks the uploaded .tar modules in ./rpc/tmp (relative to the
# current directory, it does not create ./rpc).
mkdir -p "$V/rpc_work/rpc"
cd "$V/rpc_work"

exec env LD_PRELOAD="$B/libvta.so" "$B/tvm_rpc" server \
	--host=0.0.0.0 --port=9091 --port-end=9092 --work-dir="$V/rpc_work"
