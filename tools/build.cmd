@echo off
rem Build the SDK and/or the game with the toolchain on a process-local PATH (the user's PATH stays untouched).
rem   tools\build.cmd [sdk|app|all] [release|relwithdebinfo]      (default: all release)
rem sdk: build + install the ReXGlue SDK, copy its DLLs next to the game exe. app: build mw12.exe + generated code.
setlocal
set WHAT=%1
if "%WHAT%"=="" set WHAT=all
set CFG=%2
if "%CFG%"=="" set CFG=release
if /i "%CFG%"=="release" (set SDKCFG=Release& set SUF=) else (set SDKCFG=RelWithDebInfo& set SUF=rd)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=E:\Tools\LLVM\bin;E:\Tools\CMake\bin;E:\Tools\Ninja;%PATH%
cd /d "%~dp0.."
if /i "%WHAT%"=="app" goto app
cmake --build sdk/out/build/win-amd64 --config %SDKCFG% || exit /b 1
cmake --install sdk/out/build/win-amd64 --config %SDKCFG% >nul || exit /b 1
for %%D in (rexgpu-xenos rexruntime) do copy /y sdk\out\install\win-amd64\bin\%%D%SUF%.dll app\out\build\win-amd64-%CFG%\ >nul
if /i "%WHAT%"=="sdk" exit /b 0
:app
cd app
cmake --build --preset win-amd64-%CFG% || exit /b 1
rem Codegen rewrites the module DLL's sources during the build, but they are not among its declared outputs: ninja
rem planned before they changed and leaves them uncompiled (the DLL then mixes old and new code). A second pass
rem compiles them; it takes about a second when nothing is left.
cmake --build --preset win-amd64-%CFG% || exit /b 1
