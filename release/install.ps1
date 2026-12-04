# Eureka Engine one-line installer for Windows 11 (PowerShell).
#   irm https://omenworks.dev/eureka-engine/install.ps1 | iex
param(
  [switch]$DryRun,
  [string]$ManifestUrl = "https://github.com/phenomenon0/eureka-engine/releases/latest/download/manifest.json",
  [string]$InstallDir = "$env:LOCALAPPDATA\Eureka"
)

$ErrorActionPreference = "Stop"
$Arch = if ([Environment]::Is64BitOperatingSystem) { "x86_64" } else { throw "64-bit Windows is required." }
$HasCuda = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$Variant = if ($HasCuda) { "cuda" } else { "vulkan" }
$Platform = "windows-$Arch-$Variant"

Write-Host "Eureka Engine Installer (Windows)"
Write-Host "  platform : $Platform"
Write-Host "  manifest : $ManifestUrl"
Write-Host "  install  : $InstallDir"

if ($DryRun) {
  Write-Host "  status   : dry-run ok (nothing downloaded or modified)"
  exit 0
}

$TempDir = Join-Path ([IO.Path]::GetTempPath()) ("eureka-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
try {
  $Manifest = Invoke-RestMethod -Uri $ManifestUrl
  $Entry = $Manifest.$Platform
  if (-not $Entry -or -not $Entry.url) {
    throw "No prebuilt bundle for $Platform in manifest. Build from source with apps\windows\scripts\build-windows.ps1."
  }
  $Archive = Join-Path $TempDir "eureka.zip"
  Invoke-WebRequest -Uri $Entry.url -OutFile $Archive
  if ($Entry.sha256) {
    $Got = (Get-FileHash -Path $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Got -ne $Entry.sha256.ToLowerInvariant()) {
      throw "SHA-256 mismatch (expected $($Entry.sha256), got $Got)."
    }
    Write-Host "  sha256   : verified"
  }

  New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
  Expand-Archive -Path $Archive -DestinationPath $InstallDir -Force

  $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if ($UserPath -notlike "*$InstallDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$UserPath;$InstallDir", "User")
    Write-Host "  path     : added $InstallDir to user PATH"
  }

  Write-Host ""
  Write-Host "Installed Eureka Engine to $InstallDir"
  Write-Host "  eureka doctor   # inspect GPU & recommended models"
  Write-Host "  eureka serve    # start unified server on http://localhost:9932"
  Write-Host "  Eureka.exe      # launch native Windows system tray"
} finally {
  Remove-Item -Recurse -Force $TempDir -ErrorAction SilentlyContinue
}
