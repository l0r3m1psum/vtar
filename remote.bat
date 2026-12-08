@echo off
REM Prepares the ZCU104 board (PYNQ 2.7) and runs the VTA tests on it.
REM
REM   remote.bat prepare  copies the sources needed on the board (and CMake if
REM                       it is missing), builds there the TVM runtime, the
REM                       C++ RPC server and the VTA runtime (build_runtime.sh),
REM                       restarts the RPC server and then runs the tests.
REM   remote.bat test     only runs the tests (ResNet-18 and YOLOv3 on the
REM                       board, then the simulator tests on the host).
REM
REM We expect setup_env.bat to have been called. The board must be reachable
REM with ssh without a password (key installed) and sudo must not ask for one.
REM These variables can be set before calling this script:
REM   BOARD_HOST  default 192.168.2.99 (PYNQ's default address)
REM   BOARD_USER  default xilinx
REM   BOARD_DIR   default /home/%BOARD_USER%/vtar023
REM The build on the board is incremental: the first one takes tens of minutes
REM (the board has only 2 GB of RAM, hence JOBS=2).

setlocal

if not defined BOARD_HOST set BOARD_HOST=192.168.2.99
if not defined BOARD_USER set BOARD_USER=xilinx
if not defined BOARD_DIR set "BOARD_DIR=/home/%BOARD_USER%/vtar023"
set "board=%BOARD_USER%@%BOARD_HOST%"
set "ssh=ssh -o BatchMode=yes %board%"
REM Ubuntu 20.04 has CMake 3.16, TVM and vtar.cmake need a newer one.
set cmake_name=cmake-3.27.9-linux-aarch64
set "cmake_url=https://github.com/Kitware/CMake/releases/download/v3.27.9/%cmake_name%.tar.gz"
set "board_cmake=/home/%BOARD_USER%/%cmake_name%/bin/cmake"

pushd "%~dp0" || goto :exit

if "%~1" == "prepare" goto :prepare
if "%~1" == "test" goto :test
echo Usage: remote.bat prepare^|test
popd
exit /b 1

:prepare
if not exist build (mkdir build || goto :exit)

REM CMake for the board, downloaded on the host (the board may have no
REM internet access) only if the board does not have it already.
%ssh% "test -x %board_cmake%" && goto :sources
if not exist build\%cmake_name%.tar.gz (
    curl -L -f -o build\%cmake_name%.tar.gz "%cmake_url%" || goto :exit
)
scp -q build\%cmake_name%.tar.gz %board%:/tmp/ || goto :exit
%ssh% "tar xzf /tmp/%cmake_name%.tar.gz -C /home/%BOARD_USER% && rm /tmp/%cmake_name%.tar.gz" || goto :exit

:sources
REM Only the sources needed to build the runtime (the link to the board is
REM slow): no Python package, docs, tests or the big 3rdparty libraries.
git ls-files --recurse-submodules -- build_runtime.sh vtar submodules/tvm ^
    submodules/tvm-vta/src submodules/tvm-vta/include submodules/tvm-vta/config ^
    ":(exclude)submodules/tvm/python" ":(exclude)submodules/tvm/docs" ^
    ":(exclude)submodules/tvm/tests" ":(exclude)submodules/tvm/web" ^
    ":(exclude)submodules/tvm/jvm" ":(exclude)submodules/tvm/ci" ^
    ":(exclude)submodules/tvm/docker" ":(exclude)submodules/tvm/apps/android_rpc" ^
    ":(exclude)submodules/tvm/apps/hexagon_api" ":(exclude)submodules/tvm/apps/hexagon_launcher" ^
    ":(exclude)submodules/tvm/apps/ios_rpc" ":(exclude)submodules/tvm/3rdparty/cutlass" ^
    ":(exclude)submodules/tvm/3rdparty/cutlass_fpA_intB_gemm" ":(exclude)submodules/tvm/3rdparty/libflash_attn" ^
    ":(exclude)submodules/tvm/3rdparty/flashinfer" ":(exclude)submodules/tvm/3rdparty/NVTX" ^
    ":(exclude)submodules/tvm/3rdparty/nvbench" ":(exclude)submodules/tvm/3rdparty/tensorrt_llm" ^
    ":(exclude)submodules/tvm/3rdparty/libbacktrace" ":(exclude)submodules/tvm/3rdparty/tvm-ffi/docs" ^
    ":(exclude)submodules/tvm/3rdparty/tvm-ffi/tests" ":(exclude)submodules/tvm/3rdparty/tvm-ffi/examples" ^
    ":(exclude)submodules/tvm/3rdparty/tvm-ffi/rust" > build\board_files.txt || goto :exit
"%SYSTEMROOT%\System32\tar.exe" -czf build\board_sources.tgz -T build\board_files.txt || goto :exit
scp -q build\board_sources.tgz %board%:/tmp/ || goto :exit
REM run_vta_board.py programs the FPGA and records the power with it.
scp -q python\vtar\exec\pynq_tools.py %board%:/tmp/ || goto :exit

%ssh% "mkdir -p %BOARD_DIR%/vtar && cd %BOARD_DIR% && tar xzf /tmp/board_sources.tgz && mv /tmp/pynq_tools.py vtar/ && rm /tmp/board_sources.tgz && CMAKE=%board_cmake% JOBS=2 sh build_runtime.sh" || goto :exit

REM The [c] keeps pkill from matching its own command line.
%ssh% "sudo pkill -f 'tvm_rp[c] server'; cd %BOARD_DIR% && sudo sh -c 'nohup sh vtar/start_rpc.sh > /tmp/rpc.log 2>&1 &' && sleep 3 && pgrep -f 'tvm_rp[c] server' > /dev/null" || goto :exit
echo RPC server started on %BOARD_HOST% (log in /tmp/rpc.log on the board).

:test
set "board_args=--host %BOARD_HOST% --user %BOARD_USER% --board-dir %BOARD_DIR%"
python python\run_vta_board.py %board_args% model -m resnet18_int8_per_channel -d build\dataset\imagenette2\train -n 64 --v-threads 2 || goto :exit
python python\run_vta_board.py %board_args% yolo -m yolov3_int8q --v-threads 2 build\images\dog.jpg build\images\horses.jpg build\images\person.jpg || goto :exit
python -m pytest -q -p no:cacheprovider python\test_vta_compiler.py || goto :exit

popd

:exit
if %ERRORLEVEL% neq 0 echo An error occurred!
exit /b %ERRORLEVEL%
