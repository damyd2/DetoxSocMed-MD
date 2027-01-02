@echo off
setlocal
title DetoxSocMed-MD - Windows Dashboard Installer
echo.
echo Native Windows installation - no VS Code, Docker, or cloud hosting fee.
echo Close VS Code and its port forwarding before running this installer.
echo.
if not defined DETOXSOCMED_COLAB_URL set /p "DETOXSOCMED_COLAB_URL=Optional Google Colab notebook URL (Enter for default): "
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -Command "$ErrorActionPreference='Stop'; $installer=Join-Path $env:TEMP 'install_windows_dashboard.ps1'; Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/damyd2/DetoxSocMed-MD/68cecf10f9435042fe70ccd60de218b27ebc516e/scripts/install_windows_dashboard.ps1' -OutFile $installer; if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne '88668eee4e56714c2921fe144b339f212890edb47e4fb0870fff74e3f76d4ce7') { throw 'Installer verification failed.' }; Unblock-File -LiteralPath $installer; & $installer"
if errorlevel 1 (
    echo.
    echo Installation not verified. Read the error above and share it for troubleshooting.
    pause
    exit /b 1
)
echo.
echo Dashboard installed and healthy on port 8502.
echo Opening your dashboard...
start "" "http://127.0.0.1:8502/"
pause
endlocal
exit /b 0
