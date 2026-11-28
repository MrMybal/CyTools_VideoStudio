@echo off
rem Builds the native engine into native\bin. The NVIDIA runtimes are staged at run time, never here.
setlocal
set OUT=%~dp0bin
if not exist "%OUT%" mkdir "%OUT%"
set "CYVR_VCVARS="
if defined VSINSTALLDIR if exist "%VSINSTALLDIR%VC\Auxiliary\Build\vcvars64.bat" set "CYVR_VCVARS=%VSINSTALLDIR%VC\Auxiliary\Build\vcvars64.bat"
if not defined CYVR_VCVARS (
    for /f "usebackq tokens=*" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "CYVR_VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
)
if not exist "%CYVR_VCVARS%" (
    echo Visual Studio C++ x64 build tools are required.
    exit /b 1
)
call "%CYVR_VCVARS%" >nul || exit /b 1
cd /d "%OUT%" || exit /b 1
rem /Od on the helper: an optimised build would turn its calls into jumps.
rem Relative sources also keep native assertion locations independent of the checkout.
cl /nologo /std:c++17 /EHsc /MT /LD /Od "..\probe\ngx_caller.cpp" /link /OUT:"nvngx.dll_comfy.dll" /NOIMPLIB || exit /b 1
rem Optimized release configuration; runtime validation remains in the engine.
cl /nologo /std:c++17 /EHsc /MT /O2 /DNDEBUG "..\probe\nr_sr_probe.cpp" /link /OUT:"nr_sr_probe.exe" d3d12.lib dxgi.lib || exit /b 1
cl /nologo /std:c++20 /Zc:char8_t- /EHsc /MT /O2 /DNDEBUG /wd4244 /wd4267 /wd4819 /I"..\third_party\reshadefx" "..\engine\cyvr_engine.cpp" "..\third_party\reshadefx\effect_codegen_dxbc.cpp" "..\third_party\reshadefx\effect_expression.cpp" "..\third_party\reshadefx\effect_lexer.cpp" "..\third_party\reshadefx\effect_parser_exp.cpp" "..\third_party\reshadefx\effect_parser_stmt.cpp" "..\third_party\reshadefx\effect_preprocessor.cpp" "..\third_party\reshadefx\effect_symbol_table.cpp" /link /OUT:"cyvr_engine.exe" d3d12.lib dxgi.lib d3dcompiler.lib ole32.lib windowscodecs.lib || exit /b 1
echo built %OUT%\cyvr_engine.exe
