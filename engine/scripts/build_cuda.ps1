$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not $env:CASCADE_CUDA_ARCH) { $env:CASCADE_CUDA_ARCH = "sm_89" }

if (-not $env:CUDA_PATH) {
  $root = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA"
  if (-not (Test-Path $root)) { throw "CUDA Toolkit not found. Install it from https://developer.nvidia.com/cuda-toolkit" }
  $latest = Get-ChildItem $root -Directory | Sort-Object Name -Descending | Select-Object -First 1
  $env:CUDA_PATH = $latest.FullName
}
if (-not (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) { throw "nvcc.exe not found under $env:CUDA_PATH" }
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "Visual Studio Installer not found; install Visual Studio Build Tools with the C++ workload" }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw "MSVC C++ build tools not found; nvcc requires cl.exe" }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found under $vsPath" }

cmd /c "call `"$vcvars`" >nul && set" | ForEach-Object {
  if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($matches[1])" -Value $matches[2] -ErrorAction SilentlyContinue }
}

Write-Host "CUDA_PATH=$env:CUDA_PATH"
Write-Host "CASCADE_CUDA_ARCH=$env:CASCADE_CUDA_ARCH"
cargo build --release --features cuda
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
.\target\release\cascade.exe engine kernel device
.\target\release\cascade.exe engine kernel benchmark --kind vector-add
.\target\release\cascade.exe engine kernel benchmark --kind gemm
