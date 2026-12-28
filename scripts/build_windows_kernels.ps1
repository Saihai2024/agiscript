# AGI Script 5.0 Windows 原生 DLL 一键编译脚本 (适配广州 64 核 Win11 训练机)
# 用法: powershell -ExecutionPolicy Bypass -File scripts/build_windows_kernels.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$gxx = Get-Command g++ -ErrorAction SilentlyContinue
$cl  = Get-Command cl  -ErrorAction SilentlyContinue

$kernels = @(
    @{ Src = "src/kernels/brain1_core.cpp";      Out = "agiscript/_brain1_core.dll";      Extra = "-ffp-contract=off" },
    @{ Src = "src/kernels/qgraph_core.cpp";      Out = "agiscript/_qgraph_core.dll";      Extra = "" },
    @{ Src = "src/kernels/brain_train_core.cpp"; Out = "agiscript/_brain_train_core.dll"; Extra = "" },
    @{ Src = "src/kernels/agi_vm.cpp";           Out = "agiscript/_agi_vm.dll";           Extra = "" }
)

if ($gxx) {
    Write-Host "[AGI Script] 检测到 MinGW g++: $($gxx.Source)" -ForegroundColor Cyan
    foreach ($k in $kernels) {
        Write-Host "  编译 $($k.Src) -> $($k.Out)"
        $args = @("-std=c++23", "-O3", "-march=native", "-fopenmp", "-shared", "-static-libgcc", "-static-libstdc++")
        if ($k.Extra) { $args += $k.Extra }
        $args += @($k.Src, "-o", $k.Out)
        & g++ @args
        if ($LASTEXITCODE -ne 0) { throw "编译失败: $($k.Src)" }
    }
} elseif ($cl) {
    Write-Host "[AGI Script] 检测到 MSVC cl: $($cl.Source)" -ForegroundColor Cyan
    foreach ($k in $kernels) {
        Write-Host "  编译 $($k.Src) -> $($k.Out)"
        & cl /nologo /std:c++20 /O2 /arch:AVX512 /openmp:experimental /LD $k.Src /Fe:$k.Out
        if ($LASTEXITCODE -ne 0) { throw "编译失败: $($k.Src)" }
    }
} else {
    throw "未找到 g++ (MinGW-w64) 或 cl (Visual Studio Build Tools)，请先安装其中之一。"
}

Write-Host "[AGI Script] 全部 Windows 原生 DLL 编译完成!" -ForegroundColor Green
