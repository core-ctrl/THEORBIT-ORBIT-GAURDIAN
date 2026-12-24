@echo off
echo ========================================================
echo   Starting Orbit Guardian (CyberSec Sentinel & SRE Engine)
echo   Listening on port: 8020
echo ========================================================
py -m uvicorn app.main:app --host 0.0.0.0 --port 8020 --reload
pause
