<#
.SYNOPSIS
    Orbit Guardian SLM - Resilient Unattended Training Orchestrator
    Configures laptop power plan, disables sleep, monitors GPU thermals/clocks/VRAM,
    and runs QLoRA training in a self-healing auto-resume loop.
#>

param(
    [string]$ScriptPath = "guardian\scripts\05_train_qlora.py",
    [int]$GpuPollIntervalSec = 60,
    [int]$MaxTempThreshold = 83
)

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " [ORBIT GUARDIAN] High-Reliability Training Runner" -ForegroundColor Green
Write-Host " Target Hardware: NVIDIA RTX 2050 (4GB VRAM) / 8GB RAM" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. System Power Configuration: Prevent Sleep during Training
try {
    Write-Host "[*] Setting High-Performance power plan and disabling sleep..." -ForegroundColor Cyan
    # Try high performance scheme GUID
    powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c 2>$null
    # Disable standby/sleep on AC
    powercfg /change standby-timeout-ac 0
    powercfg /change monitor-timeout-ac 30
    powercfg /change hibernate-timeout-ac 0
    Write-Host "[+] Power plan tuned for uninterrupted ML execution." -ForegroundColor Green
} catch {
    Write-Warning "Could not adjust powercfg settings automatically: $_"
}

# 2. Setup GPU Logging Directory and File
$LogDir = "guardian\logs"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}
$GpuLogFile = Join-Path $LogDir "gpu.csv"
if (-not (Test-Path $GpuLogFile)) {
    "Timestamp,Temperature_C,Memory_Used_MB,Memory_Total_MB,GPU_Util_Pct,SM_Clock_MHz,Throttle_Warning" | Out-File -FilePath $GpuLogFile -Encoding utf8
}

# 3. Start Background GPU Telemetry Monitor Job
$GpuMonitorScript = {
    param($CsvPath, $Interval, $MaxTemp)
    while ($true) {
        $timestamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        $smi = & nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu,clocks.current.sm --format=csv,noheader,nounits 2>$null
        if ($smi) {
            $parts = $smi -split ',' | ForEach-Object { $_.Trim() }
            if ($parts.Count -ge 5) {
                $temp = [int]$parts[0]
                $memUsed = $parts[1]
                $memTotal = $parts[2]
                $util = $parts[3]
                $smClock = $parts[4]
                $warning = ""
                if ($temp -gt $MaxTemp) {
                    $warning = "HIGH_TEMP_THROTTLE_RISK"
                    Write-Host "`n[ALERT] GPU Temperature is $temp°C (> $MaxTemp°C)! Please inspect cooling pad." -ForegroundColor Red
                }
                "$timestamp,$temp,$memUsed,$memTotal,$util,$smClock,$warning" | Out-File -FilePath $CsvPath -Append -Encoding utf8
            }
        }
        Start-Sleep -Seconds $Interval
    }
}

$MonitorJob = Start-Job -ScriptBlock $GpuMonitorScript -ArgumentList (Resolve-Path $GpuLogFile).Path, $GpuPollIntervalSec, $MaxTempThreshold
Write-Host "[+] GPU Telemetry Logger active -> $GpuLogFile (Interval: ${GpuPollIntervalSec}s)" -ForegroundColor Green

# 4. Training Execution & Auto-Resume Loop
$MaxRetries = 10
$Attempt = 0
$Success = $false

try {
    while ($Attempt -lt $MaxRetries -and -not $Success) {
        $Attempt++
        Write-Host "`n==========================================================" -ForegroundColor Cyan
        Write-Host " Starting/Resuming Training Loop (Attempt $Attempt of $MaxRetries)..." -ForegroundColor Yellow
        $pythonExe = Join-Path (Get-Location).Path ".venv\Scripts\python.exe"
        if (-not (Test-Path $pythonExe)) { $pythonExe = "py" }
        Write-Host " Executing: $pythonExe $ScriptPath" -ForegroundColor Gray
        Write-Host "==========================================================" -ForegroundColor Cyan

        # Run training synchronously
        $proc = Start-Process -FilePath $pythonExe -ArgumentList $ScriptPath -NoNewWindow -PassThru -Wait
        $exitCode = $proc.ExitCode

        if ($exitCode -eq 0) {
            Write-Host "`n[+] Training completed successfully with exit code 0!" -ForegroundColor Green
            $Success = $true
            break
        } else {
            Write-Warning "`n[!] Training process exited with code $exitCode."
            Write-Host "[*] Cooling down for 15 seconds before auto-resuming from checkpoint..." -ForegroundColor Yellow
            Start-Sleep -Seconds 15
        }
    }
} finally {
    # Clean up telemetry job
    if ($MonitorJob) {
        Stop-Job $MonitorJob | Out-Null
        Remove-Job $MonitorJob | Out-Null
        Write-Host "[*] GPU Telemetry job stopped." -ForegroundColor Gray
    }
}

if (-not $Success) {
    Write-Error "Training loop terminated without full completion after $MaxRetries attempts."
    exit 1
}
