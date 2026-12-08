#!/bin/sh
# Builds, on the board, what is needed to run the VTA models with TVM v0.23:
#   * submodules/tvm/build/libtvm_runtime.so (and libtvm_ffi.so)
#   * submodules/tvm/build/apps/cpp_rpc/tvm_rpc, the C++ RPC server (the
#     Python one needs Python >= 3.9, PYNQ 2.7 has 3.8)
#   * submodules/tvm/build/libvta.so, the VTA runtime with the FPGA driver
#     (built with TVM, see vtar/vtar.cmake)
# Run it from the root of the repository (only the sources are needed). CMAKE
# and JOBS can be set in the environment.

set -e
ROOT="`pwd`"
CMAKE="${CMAKE:-cmake}"
JOBS="${JOBS:-2}" # the board has only 2 GB of RAM

(
	cd submodules/tvm
	mkdir -p build
	cd build
	# The VTA configuration of the board (vta_config.json in the build
	# directory overrides the one in tvm-vta).
	cp -f "$ROOT/submodules/tvm-vta/config/zcu104_sample.json" vta_config.json
	cp -f ../cmake/config.cmake .
	cat >>config.cmake <<EOF
set(CMAKE_BUILD_TYPE Release)
set(USE_LLVM OFF)
set(USE_LIBBACKTRACE OFF)
set(TVM_FFI_USE_LIBBACKTRACE OFF)
set(USE_CPP_RPC ON)
set(THREADS_PREFER_PTHREAD_FLAG TRUE)
# The C++ tests (tests/cpp) are not needed, do not build them if GTest is installed.
set(CMAKE_DISABLE_FIND_PACKAGE_GTest TRUE)
set(USE_VTA_FPGA ON)
set(VTA_HW_PATH "$ROOT/submodules/tvm-vta")
cmake_language(DEFER DIRECTORY \${CMAKE_SOURCE_DIR} CALL include "$ROOT/vtar/vtar.cmake")
EOF
	"$CMAKE" ..
	"$CMAKE" --build . --target tvm_runtime tvm_rpc vta --parallel "$JOBS"
)
