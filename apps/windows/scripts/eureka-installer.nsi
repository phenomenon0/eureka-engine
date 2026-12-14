; Eureka Engine NSIS Windows Installer (Per-User, Zero UAC Prompt)
; Built via: makensis /DVERSION=0.6.0-beta /DSTAGE_DIR=... /DOUT_FILE=... eureka-installer.nsi
!include "MUI2.nsh"
!include "FileFunc.nsh"

!ifndef VERSION
  !define VERSION "0.6.0-beta"
!endif
!ifndef STAGE_DIR
  !error "STAGE_DIR must be defined"
!endif
!ifndef OUT_FILE
  !define OUT_FILE "Eureka-Engine-${VERSION}-windows-x64-setup.exe"
!endif

Name "Eureka Engine ${VERSION}"
OutFile "${OUT_FILE}"
Unicode True
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\Eureka Engine"
InstallDirRegKey HKCU "Software\OmenWorks\EurekaEngine" "InstallDir"
SetCompressor /SOLID lzma

!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\Eureka.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Launch Eureka Engine Tray"
!define MUI_FINISHPAGE_LINK "Open Quick Start Guide on omenworks.dev"
!define MUI_FINISHPAGE_LINK_LOCATION "https://omenworks.dev/downloads#quickstart"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "Eureka Engine" SecMain
  SetOutPath "$INSTDIR"
  File /r "${STAGE_DIR}\*.*"

  WriteUninstaller "$INSTDIR\Uninstall.exe"

  ; Start Menu shortcuts
  CreateDirectory "$SMPROGRAMS\Eureka Engine"
  IfFileExists "$INSTDIR\Eureka.exe" 0 +2
    CreateShortcut "$SMPROGRAMS\Eureka Engine\Eureka Engine.lnk" "$INSTDIR\Eureka.exe"
  CreateShortcut "$SMPROGRAMS\Eureka Engine\Eureka Quick Start (Terminal).lnk" \
    "$SYSDIR\cmd.exe" '/k "$INSTDIR\eureka.exe" quickstart'
  CreateShortcut "$SMPROGRAMS\Eureka Engine\Uninstall Eureka Engine.lnk" "$INSTDIR\Uninstall.exe"

  ; Register install path and Add/Remove Programs
  WriteRegStr HKCU "Software\OmenWorks\EurekaEngine" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine" "DisplayName" "Eureka Engine (${VERSION})"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine" "Publisher" "OmenWorks"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine" "URLInfoAbout" "https://omenworks.dev/downloads"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine" "NoRepair" 1

  ; Register eureka:// deep link handler
  WriteRegStr HKCU "Software\Classes\eureka" "" "URL:Eureka Engine Protocol"
  WriteRegStr HKCU "Software\Classes\eureka" "URL Protocol" ""
  IfFileExists "$INSTDIR\Eureka.exe" 0 +2
    WriteRegStr HKCU "Software\Classes\eureka\shell\open\command" "" '"$INSTDIR\Eureka.exe" "%1"'

  ; Add $INSTDIR to user PATH safely via PowerShell
  nsExec::ExecToLog 'powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$p=[Environment]::GetEnvironmentVariable(\"Path\",\"User\"); if (-not $p) { $p=\"\" }; $parts=$p -split \";\" | Where-Object { $_ -ne \"\" }; if ($parts -notcontains \"$INSTDIR\") { [Environment]::SetEnvironmentVariable(\"Path\", (($parts + \"$INSTDIR\") -join \";\"), \"User\") }"'
SectionEnd

Section "Uninstall"
  Delete "$SMPROGRAMS\Eureka Engine\Eureka Engine.lnk"
  Delete "$SMPROGRAMS\Eureka Engine\Eureka Quick Start (Terminal).lnk"
  Delete "$SMPROGRAMS\Eureka Engine\Uninstall Eureka Engine.lnk"
  RMDir "$SMPROGRAMS\Eureka Engine"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\EurekaEngine"
  DeleteRegKey HKCU "Software\OmenWorks\EurekaEngine"
  DeleteRegKey HKCU "Software\Classes\eureka"
  nsExec::ExecToLog 'powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$p=[Environment]::GetEnvironmentVariable(\"Path\",\"User\"); if ($p) { $parts=($p -split \";\") | Where-Object { $_ -ne \"\" -and $_ -ne \"$INSTDIR\" }; [Environment]::SetEnvironmentVariable(\"Path\", ($parts -join \";\"), \"User\") }"'
  RMDir /r "$INSTDIR"
SectionEnd
