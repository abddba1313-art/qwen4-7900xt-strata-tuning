@echo off
REM build pr7774 tree with the PRODUCTION toolchain: TheRock 10.2.0a20261022 (AMD clang 24) - ASCII only
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (echo vcvars failed & exit /b 1)
set SDK=D:\StrataSrc\toolchain\sdk
set CORE=%SDK%\rocm
set DEVEL=%SDK%\rocm
set "PATH=%CORE%\bin;%CORE%\lib\llvm\bin;%DEVEL%\bin;D:\tools\cmake\cmake-3.31.6-windows-x86_64\bin;C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
set "ROCM_PATH=%CORE%"
set "HIP_PATH=%CORE%"
set "HIP_PLATFORM=amd"
set "HIP_DEVICE_LIB_PATH=%CORE%\lib\llvm\amdgcn\bitcode"
set SRC=D:\StrataSrc\pr7774\src\engine
set BLD=D:\StrataSrc\build-tr24
if not exist %BLD%\build.ninja (
  cmake -S %SRC% -B %BLD% -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 "-DCMAKE_C_COMPILER=%CORE%\lib\llvm\bin\clang.exe" "-DCMAKE_CXX_COMPILER=%CORE%\lib\llvm\bin\clang.exe" "-DCMAKE_HIP_COMPILER=%CORE%\lib\llvm\bin\clang.exe" -DCMAKE_C_SIMULATE_ID=MSVC -DCMAKE_CXX_SIMULATE_ID=MSVC -DCMAKE_HIP_SIMULATE_ID=MSVC -DCMAKE_HIP_COMPILER_ID=Clang -DCMAKE_HIP_COMPILER_VERSION=24.0.0 "-DCMAKE_HIP_FLAGS=-Xclang -fno-cuda-host-device-constexpr" -DCMAKE_HIP_COMPILER_WORKS=1 -DCMAKE_HIP_EXTENSIONS_COMPUTED_DEFAULT=OFF -DCMAKE_HIP_STANDARD_COMPUTED_DEFAULT=17 "-Dhip_DIR=%DEVEL%\lib\cmake\hip" "-DAMDDeviceLibs_DIR=%DEVEL%\lib\cmake\AMDDeviceLibs" "-DCMAKE_PREFIX_PATH=%DEVEL%;%CORE%"
  if errorlevel 1 (echo CONFIGURE FAILED & exit /b 1)
)
cmake --build %BLD% --target %* -j 8
exit /b %errorlevel%