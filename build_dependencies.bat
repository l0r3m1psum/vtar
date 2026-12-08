@echo off
REM Build all dependencies for the project

if not defined installdir (
	echo installdir is not set, call setup_env.bat first. 1>&2
	exit /b 1
)

setlocal

set target=install

pushd submodules

    pushd cpython || goto :exit
        pushd PCbuild || goto :exit
            REM TODO: This should work with the -E flag i.e. we should include
            REM all python's essential dependencies as submodules. To do so add
            REM flags:
            REM     --no-ctypes --no-ssl --no-tkinter
            REM and download
            REM     bzip2 sqlite xz zlib
            REM as get_externals.bat does.
            call .\build.bat || goto :exit
            REM TODO: call clean.bat when %target% is clean
        popd || goto :exit

        call .\python.bat PC\layout ^
            --include-stable ^
            --include-pip ^
            --include-pip-user ^
            --include-distutils ^
            --include-venv ^
            --include-dev ^
            --include-tcltk ^
            --copy "%installdir%\Programs\Python" || goto :exit
    popd || goto :exit

    pushd llvm-project || goto :exit
        if not exist llvm\build (mkdir llvm\build || goto :exit)
        pushd llvm\build || goto :exit
            REM Release with the static CRT (/MT), as build_tvm.bat expects
            REM (USE_MSVC_MT). The Visual Studio generator ignores
            REM CMAKE_BUILD_TYPE, the configuration is given to --build.
            REM Only the targets used by the project (the host and the ARM
            REM boards), all of them take much longer to build.
            cmake "-DCMAKE_INSTALL_PREFIX=%installdir%\Programs\LLVM" ^
                -DLLVM_ENABLE_PROJECTS=clang ^
                "-DLLVM_TARGETS_TO_BUILD=X86;AArch64;ARM" ^
                -DLLVM_INCLUDE_TESTS=OFF ^
                -DLLVM_INCLUDE_BENCHMARKS=OFF ^
                -DLLVM_INCLUDE_EXAMPLES=OFF ^
                -DLLVM_ENABLE_LIBXML2=OFF ^
                -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
                -DCMAKE_BUILD_TYPE=Release .. || goto :exit
            cmake --build . --config Release --target %target% --parallel %NUMBER_OF_PROCESSORS% || goto :exit
            if not exist "%installdir%\Programs\LLVM\bin\gcc.exe" (
                mklink /h "%installdir%\Programs\LLVM\bin\gcc.exe" ^
                    "%installdir%\Programs\LLVM\bin\clang.exe" || goto :exit
            )
        popd || goto :exit
    popd || goto :exit

popd || goto :exit

endlocal

:exit
if %ERRORLEVEL% neq 0 echo An error occurred!
exit /b %ERRORLEVEL%