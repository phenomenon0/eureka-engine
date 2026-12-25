# Eureka Engine one-line installer for Windows 11 (PowerShell).
#   irm https://omenworks.dev/eureka-engine/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://omenworks.dev/eureka-engine/install.ps1))) -CliOnly
#   & ([scriptblock]::Create((irm https://omenworks.dev/eureka-engine/install.ps1))) -Prerelease
param(
  [switch]$DryRun,
  [switch]$CliOnly,
  [switch]$Prerelease,
  [ValidateSet("auto", "cuda", "vulkan", "cpu", "cli")]
  [string]$Variant = "auto",
  [string]$ManifestUrl = "",
  [string]$InstallDir = "$env:LOCALAPPDATA\Eureka"
)

$ErrorActionPreference = "Stop"
$Arch = if ([Environment]::Is64BitOperatingSystem) { "x86_64" } else {
  Write-Host "Eureka Engine requires 64-bit Windows." -ForegroundColor Red
  exit 1
}

if ($Variant -eq "auto") {
  $HasCuda = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
  $Variant = if ($HasCuda) { "cuda" } else { "vulkan" }
}

if ([string]::IsNullOrWhiteSpace($ManifestUrl)) {
  if ($Prerelease) {
    $Releases = Invoke-RestMethod -Uri "https://api.github.com/repos/phenomenon0/eureka-engine/releases?per_page=10"
    $Tag = ($Releases | Where-Object { $_.prerelease -eq $true -or $_.tag_name -match "experimental" } | Select-Object -First 1).tag_name
    if ($Tag) {
      $ManifestUrl = "https://github.com/phenomenon0/eureka-engine/releases/download/$Tag/manifest.json"
    } else {
      $ManifestUrl = "https://github.com/phenomenon0/eureka-engine/releases/latest/download/manifest.json"
    }
  } else {
    $ManifestUrl = "https://github.com/phenomenon0/eureka-engine/releases/latest/download/manifest.json"
  }
}

$PrimaryPlatform = "windows-$Arch-$Variant"
$FallbackOrder = switch ($Variant) {
  "cuda"   { @("windows-$Arch-cuda", "windows-$Arch-vulkan", "windows-$Arch-cpu", "windows-$Arch-cli") }
  "vulkan" { @("windows-$Arch-vulkan", "windows-$Arch-cpu", "windows-$Arch-cli") }
  "cpu"    { @("windows-$Arch-cpu", "windows-$Arch-cli") }
  default  { @("windows-$Arch-cli") }
}

Write-Host "Eureka Engine Installer (Windows)"
Write-Host "  platform : $PrimaryPlatform"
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
  $PlatTable = if ($Manifest.platforms) { $Manifest.platforms } else { $Manifest }

  $SelectedPlatform = $null
  $Entry = $null
  foreach ($Cand in $FallbackOrder) {
    $Prop = $PlatTable.PSObject.Properties[$Cand]
    if ($Prop -and $Prop.Value -and $Prop.Value.url) {
      $SelectedPlatform = $Cand
      $Entry = $Prop.Value
      break
    }
  }

  if (-not $Entry) {
    Write-Host ""
    Write-Host "No prebuilt Windows bundle is published in this release yet ($PrimaryPlatform)." -ForegroundColor Yellow
    Write-Host "Options:"
    Write-Host "  1. Check experimental/desktop .exe installers: https://github.com/phenomenon0/eureka-engine/releases"
    Write-Host "  2. Try the experimental prerelease channel:"
    Write-Host "     & ([scriptblock]::Create((irm https://omenworks.dev/eureka-engine/install.ps1))) -Prerelease"
    Write-Host "  3. Build natively on Windows from source:"
    Write-Host "     git clone -b experimental https://github.com/phenomenon0/eureka-engine"
    Write-Host "     cd eureka-engine"
    Write-Host "     .\apps\windows\scripts\build-windows.ps1"
    exit 1
  }

  if ($SelectedPlatform -ne $PrimaryPlatform) {
    Write-Host "  fallback : $PrimaryPlatform unavailable; using $SelectedPlatform" -ForegroundColor Yellow
  }

  $ArchiveUrl = if ($Entry.url -match "^https?://") { $Entry.url } else { ($ManifestUrl -replace "/[^/]+$", "") + "/" + $Entry.url }
  $Archive = Join-Path $TempDir "eureka.zip"
  Write-Host "  archive  : $ArchiveUrl"
  Invoke-WebRequest -Uri $ArchiveUrl -OutFile $Archive
  if ($Entry.sha256) {
    $Got = (Get-FileHash -Path $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Got -ne $Entry.sha256.ToLowerInvariant()) {
      throw "SHA-256 mismatch (expected $($Entry.sha256), got $Got)."
    }
    Write-Host "  sha256   : verified"
  }

  New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
  Expand-Archive -Path $Archive -DestinationPath $InstallDir -Force

  if ($CliOnly -and (Test-Path (Join-Path $InstallDir "Eureka.exe"))) {
    Remove-Item -Force (Join-Path $InstallDir "Eureka.exe") -ErrorAction SilentlyContinue
  }

  $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if ($UserPath -notlike "*$InstallDir*") {
    $NewPath = if ([string]::IsNullOrWhiteSpace($UserPath)) { $InstallDir } else { "$UserPath;$InstallDir" }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "  path     : added $InstallDir to user PATH"
  }

  Write-Host ""
  Write-Host "Installed Eureka Engine ($SelectedPlatform) to $InstallDir"
  Write-Host "  eureka quickstart  # 1-minute starter test: small 0.8B chat + Phonon voice (~600 MB)"
  Write-Host "  eureka doctor      # inspect GPU & recommended models"
  if ($CliOnly) {
    Write-Host "  eureka serve --no-webui  # start headless API on http://localhost:9932"
  } else {
    Write-Host "  eureka serve       # start unified server on http://localhost:9932"
    Write-Host "  Eureka.exe         # launch native Windows system tray"
  }
} finally {
  Remove-Item -Recurse -Force $TempDir -ErrorAction SilentlyContinue
}
