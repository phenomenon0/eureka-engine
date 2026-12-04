# Build Eureka.exe (Win32 System Tray) + eureka.exe (Unified CLI/Daemon) in scratch.
param(
  [string]$OutDir = "$env:TEMP\eureka-windows-dist"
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

$Stage = Join-Path $OutDir "Eureka-Windows"
New-Item -ItemType Directory -Force -Path $Stage | Out-Null
Copy-Item (Join-Path $OutDir "cargo-target\release\eureka.exe") (Join-Path $Stage "eureka.exe")
Copy-Item (Join-Path $CmakeBuild "Release\Eureka.exe") (Join-Path $Stage "Eureka.exe")
Compress-Archive -Force -Path "$Stage\*" -DestinationPath (Join-Path $OutDir "Eureka-Windows-x64.zip")
Write-Host "Built: $(Join-Path $OutDir 'Eureka-Windows-x64.zip')"
