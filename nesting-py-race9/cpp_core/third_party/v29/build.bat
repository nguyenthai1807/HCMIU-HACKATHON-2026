@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 >nul
cd /d D:\UIT\IU\nesting-py-v7.1\cpp_core\third_party\v29
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 /FI msvc_shim29.h solver.cpp /Fe:D:\UIT\IU\nesting-py-v7.1\exe_ab\v29.exe
