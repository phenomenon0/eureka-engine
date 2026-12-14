# Build Eureka Windows bundle: eureka.exe (CLI/Daemon) + Eureka.exe (Win32 System Tray)
# + native Windows engine (backends\windows\build.ps1: engine_gpu/engine_vulkan/engine_cpu/gguf2pack/llb-tok/eureka-repack)
# + optional NSIS setup .exe installer (Eureka-Engine-<Version>-windows-x64-setup.exe).
param(
  [string]$OutDir = "$env:TEMP\eureka-windows-dist",
  [string]$Version = "0.6.0-beta",
  [ValidateSet("cuda", "vulkan", "cpu", "cli")]
  [string]$Variant = "vulkan",
  [switch]$CliOnly,
  [switch]$BuildInstaller
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Repo = Split-Path -Parent (Split-Path -Parent $Root)
$VerClean = $Version -replace '^v', ''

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
if (Test-Path (Join-Path $Repo "LICENSE")) {
  Copy-Item (Join-Path $Repo "LICENSE") (Join-Path $Stage "LICENSE")
}
if (-not $CliOnly) {
  $TrayExe = Join-Path $CmakeBuild "Release\Eureka.exe"
  if (-not (Test-Path $TrayExe)) { $TrayExe = Join-Path $CmakeBuild "Eureka.exe" }
  if (Test-Path $TrayExe) { Copy-Item $TrayExe (Join-Path $Stage "Eureka.exe") }
}

if (-not $CliOnly -and $Variant -ne "cli") {
  $BuildScript = Join-Path $Repo "backends\windows\build.ps1"
  if (Test-Path $BuildScript) {
    $BuildArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $BuildScript)
    if ($Variant -ne "cuda") { $BuildArgs += "-NoCuda" }
    if ($Variant -eq "cpu") { $BuildArgs += @("-NoVulkan", "-NoCreative") }
    & pwsh @BuildArgs
    if ($LASTEXITCODE -ne 0) {
      Write-Warning "Native engine build ($Variant) exited with $LASTEXITCODE; continuing with available binaries."
    }
    $EngineBuildRoot = Join-Path $Repo "build\win"
    if (Test-Path $EngineBuildRoot) {
      foreach ($Bin in @("engine_gpu.exe", "engine_vulkan.exe", "engine_cpu.exe", "llb-serve.exe", "gguf2pack.exe", "llb-tok.exe", "eureka-repack.exe", "eureka-creative-serve.exe", "ec-perception-cli.exe", "qwen35-cli.exe")) {
        $Found = Get-ChildItem -Path $EngineBuildRoot -Recurse -Filter $Bin -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($Found) {
          Copy-Item $Found.FullName (Join-Path $Stage $Bin) -Force
        }
      }
    }
  }
}

$ZipName = "eureka-windows-x86_64-$Variant-$VerClean.zip"
$ZipPath = Join-Path $OutDir $ZipName
Compress-Archive -Force -Path "$Stage\*" -DestinationPath $ZipPath
$Sha = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -Path "$ZipPath.sha256" -Value "$Sha  $ZipName"
Write-Host "Built archive: $ZipPath ($Sha)"

if ($BuildInstaller -and -not $CliOnly) {
  $MakensisExe = $null
  $Cmd = Get-Command makensis.exe -ErrorAction SilentlyContinue
  if ($Cmd) { $MakensisExe = $Cmd.Source }
  if (-not $MakensisExe) {
    foreach ($Cand in @("C:\Program Files (x86)\NSIS\makensis.exe", "C:\Program Files\NSIS\makensis.exe")) {
      if (Test-Path $Cand) { $MakensisExe = $Cand; break }
    }
  }
  if ($MakensisExe) {
    $NsiScript = Join-Path $PSScriptRoot "eureka-installer.nsi"
    $ExeName = "Eureka-Engine-$VerClean-windows-x64-setup.exe"
    $ExePath = Join-Path $OutDir $ExeName
    & $MakensisExe "/DVERSION=$VerClean" "/DSTAGE_DIR=$Stage" "/DOUT_FILE=$ExePath" $NsiScript
    if ($LASTEXITCODE -ne 0) { throw "makensis failed with exit code $LASTEXITCODE" }
    $ExeSha = (Get-FileHash -Path $ExePath -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -Path "$ExePath.sha256" -Value "$ExeSha  $ExeName"
    Write-Host "Built NSIS installer: $ExePath ($ExeSha)"
  } else {
    Write-Warning "makensis.exe not found; skipping NSIS .exe installer build."
  }
}
