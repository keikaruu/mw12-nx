@echo off
rem Builds tools\shaders\out\mw12_hlsl.exe (XenosRecomp driver) with the repo's LLVM; PATH changes stay local.
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=E:\Tools\LLVM\bin;%PATH%
cd /d "%~dp0"
if not exist out mkdir out
clang++ -std=c++20 -O2 -DFMT_HEADER_ONLY -DXXH_INLINE_ALL -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -DNFSMW_RECOMP -DMW12_RECOMP ^
  -fms-extensions -Wno-switch -Wno-unused-variable -Wno-null-arithmetic -Wno-deprecated-declarations ^
  -I..\..\sdk\thirdparty\fmt\include -I..\..\sdk\thirdparty\xxHash -IXenosRecomp ^
  -include XenosRecomp\pch_min.h ^
  XenosRecomp\shader_recompiler.cpp mw12_hlsl.cpp -o out\mw12_hlsl.exe || exit /b 1
echo built out\mw12_hlsl.exe
