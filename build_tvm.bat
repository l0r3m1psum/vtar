@echo off

if not defined installdir (
	echo installdir is not set, call setup_env.bat first. 1>&2
	exit /b 1
)

setlocal

set "tvm_prefix=%installdir%\Programs\TVM"
set target=install

set "repo=%CD:\=/%"
pushd submodules\tvm || goto :exit
    REM git submodule update --init --recursive || goto :exit
    if not exist build (mkdir build || goto :exit)
    pushd build || goto :exit
        copy /y ..\cmake\config.cmake . || goto :exit
        REM No parenthesized blocks here: the ) of the CMake commands would close them.
        echo set(USE_LLVM "llvm-config --ignore-libllvm --link-static") >> config.cmake || goto :exit
        echo set(HIDE_PRIVATE_SYMBOLS ON) >> config.cmake || goto :exit
        REM TVM is built in Release with the static CRT (USE_MSVC_MT, /MT), the
        REM same as the static libraries of the LLVM built by build_dependencies.bat.
        echo set(USE_MSVC_MT ON) >> config.cmake || goto :exit
        REM vtar.cmake runs vta_config.py with FindPython3: use the first Python
        REM in the PATH (setup_env.bat's), not one found in the registry.
        echo set(Python3_FIND_REGISTRY NEVER) >> config.cmake || goto :exit
        echo set(USE_VTA_FSIM ON) >> config.cmake || goto :exit
        echo set(VTA_HW_PATH "%repo%/submodules/tvm-vta") >> config.cmake || goto :exit
        echo cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL include "%repo%/vtar/vtar.cmake") >> config.cmake || goto :exit

        cmake "-DCMAKE_INSTALL_PREFIX=%tvm_prefix%" .. || goto :exit
        cmake --build . --config Release --target %target% --parallel %NUMBER_OF_PROCESSORS% || goto :exit
        if "%target%" == "clean" (exit /b 0)
    popd || goto :exit

    REM TVM's Python bindings are built on top of the tvm-ffi package.
    python -m pip install .\3rdparty\tvm-ffi || goto :exit
    set "TVM_LIBRARY_PATH=%tvm_prefix%\lib" || goto :exit
    REM --no-build-isolation makes it faster
    python -m pip install --no-build-isolation .\python || goto :exit
    python -c "import tvm; print(tvm.__file__); print('\n'.join(f'{k}: {v}' for k, v in tvm.support.libinfo().items()))" || goto :exit
popd || goto :exit

endlocal

:exit
if %ERRORLEVEL% neq 0 echo An error occurred!
exit /b %ERRORLEVEL%
