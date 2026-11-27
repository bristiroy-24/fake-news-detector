@echo off
title Fake News Detector - server
cd /d "%~dp0"

if not exist venv\Scripts\python.exe (
    echo Setting up the virtual environment, this only happens once...
    python -m venv venv
    venv\Scripts\python.exe -m pip install -r requirements.txt
)

rem if the server is already running just open the page again
curl -s -o nul http://127.0.0.1:8000/health
if %errorlevel%==0 (
    echo Server is already running, opening the page...
    call :openbrowser
    exit /b
)

rem open chrome once the model has loaded (opening it right away showed "can't connect")
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "while ($true) { try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 } }; $u = 'http://127.0.0.1:8000/?v=' + (Get-Random); try { Start-Process chrome $u -ErrorAction Stop } catch { Start-Process $u }"

echo Starting server at http://127.0.0.1:8000
echo Keep this window open while using the app. Close it (or press Ctrl+C) to stop.
echo.
venv\Scripts\python.exe -m uvicorn main:app
pause
exit /b

:openbrowser
rem the ?v= part makes chrome load a fresh copy instead of an old saved one
start "" chrome "http://127.0.0.1:8000/?v=%random%" 2>nul || start "" "http://127.0.0.1:8000/?v=%random%"
exit /b
