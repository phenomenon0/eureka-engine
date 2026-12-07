# Build Eureka Windows bundle: eureka.exe (CLI/Daemon) + Eureka.exe (Win32 System Tray)
# + optional native Windows engine (backends\windows\build.ps1: engine_gpu/engine_vulkan/engine_cpu/llb-serve/eureka-repack).
param(
  [string]$OutDir = "$env:TEMP\eureka-windows-dist",
  [string]$Version = "0.6.0-experimental",
  [ValidateSet("cuda", "vulkan", "cpu", "cli")]
  [string]$Variant = "vulkan",
  [switch]$CliOnly
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Repo = Split-Path -Parent (Split-Path -Parent $Root)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$env:CARGO_TARGET_DIR = Join-Path $OutDir "cargo-target"
cargo build --release --manifest-path (Join-Path $Repo "cli\eureka\Cargo.toml")

$CmakeBuild = Join-Path $OutDir "tray-build"
cmake -S $Root -B $CmakeBuild -DCMAKE_BUILD_TYPE=Release
cmake --build $CmakeBuild --config Release

$Stage = Join-Path $OutDir "Eureka-Windows-$Variant"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

Copy-Item (Join-Path $OutDir "cargo-target\release\eureka.exe") (Join-Path $Stage "eureka.exe")
if (-not $CliOnly) {
  $TrayExe = Join-Path $CmakeBuild "Release\Eureka.exe"
  if (-not (Test-Path $TrayExe)) { $TrayExe = Join-Path $CmakeBuild "Eureka.exe" }
  if (Test-Path $TrayExe) { Copy-Item $TrayExe (Join-Path $Stage "Eureka.exe") }
}

if (-not $CliOnly -and $Variant -ne "cli") {
  $EngineOut = Join-Path $OutDir "engine-$Variant"
  $BuildScript = Join-Path $Repo "backends\windows\build.ps1"
  if (Test-Path $BuildScript) {
    $BuildArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $BuildScript, "-Out", $EngineOut)
    if ($Variant -eq "cpu") { $BuildArgs += "-CpuOnly" }
    & pwsh @BuildArgs
    if ($LASTEXITCODE -ne 0) {
      Write-Warning "Native engine build ($Variant) exited with $LASTEXITCODE; continuing with available binaries."
    }
    foreach ($Bin in @("engine_gpu.exe", "engine_vulkan.exe", "engine_cpu.exe", "llb-serve.exe", "gguf2pack.exe", "llb-tok.exe", "eureka-repack.exe", "eureka-creative-serve.exe", "ec-perception-cli.exe")) {
      $Found = Get-ChildItem -Path $EngineOut -Recurse -Filter $Bin -ErrorAction SilentlyContinue | Select-Object -First 1
      if ($Found) {
        Copy-Item $Found.FullName (Join-Path $Stage $Bin)
      }
    }
  }
}

$ZipName = "eureka-windows-x86_64-$Variant-$Version.zip"
$ZipPath = Join-Path $OutDir $ZipName
Compress-Archive -Force -Path "$Stage\*" -DestinationPath $ZipPath
$Sha = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -Path "$ZipPath.sha256" -Value "$Sha  $ZipName"
Write-Host "Built: $ZipPath ($Sha)"
