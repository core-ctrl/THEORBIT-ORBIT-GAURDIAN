Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Starting Orbit Guardian (CyberSec Sentinel & SRE Engine) " -ForegroundColor Green
Write-Host "  Listening on port: 8020                               " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
py -m uvicorn app.main:app --host 0.0.0.0 --port 8020 --reload
