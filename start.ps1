# LiverAI - Single-command launcher (PowerShell)
# Usage: Right-click -> Run with PowerShell
#    OR: Open PowerShell in this folder and type: .\start.ps1

$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
$PY   = "C:\Users\mithu\AppData\Local\Programs\Python\Python311\python.exe"
$BACK = Join-Path $ROOT "backend"
$FRONT= Join-Path $ROOT "frontend"

Write-Host ""
Write-Host "  ============================================" -ForegroundColor Cyan
Write-Host "   LiverAI - Explainable AI Liver Prediction" -ForegroundColor Cyan
Write-Host "  ============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Backend  -> http://localhost:8000" -ForegroundColor Green
Write-Host "  Frontend -> http://localhost:3000" -ForegroundColor Green
Write-Host ""
Write-Host "  Close this window to stop both servers." -ForegroundColor Yellow
Write-Host "  ============================================" -ForegroundColor Cyan
Write-Host ""

# Kill anything already on these ports
foreach ($port in @(8000, 3000)) {
    $conn = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    if ($conn) {
        $pid_ = $conn[0].OwningProcess
        if ($pid_ -gt 4) {
            Stop-Process -Id $pid_ -Force -ErrorAction SilentlyContinue
            Write-Host "  Cleared existing process on port $port" -ForegroundColor DarkYellow
        }
    }
}

Start-Sleep -Seconds 1

# Start backend
$backendJob = Start-Job -Name "LiverAI-Backend" -ScriptBlock {
    param($py, $dir)
    Set-Location $dir
    & $py -m uvicorn main:app --host 0.0.0.0 --port 8000
} -ArgumentList $PY, $BACK

Write-Host "  [1/2] Backend started (Job: $($backendJob.Id))" -ForegroundColor Green

# Give backend 5 seconds to boot before frontend tries to connect
Start-Sleep -Seconds 5

# Start frontend
$frontendJob = Start-Job -Name "LiverAI-Frontend" -ScriptBlock {
    param($dir)
    Set-Location $dir
    npm start
} -ArgumentList $FRONT

Write-Host "  [2/2] Frontend started (Job: $($frontendJob.Id))" -ForegroundColor Green
Write-Host ""
Write-Host "  Waiting for servers... (browser will open automatically)" -ForegroundColor Cyan
Write-Host ""

# Stream output from both jobs until user presses Ctrl+C
try {
    while ($true) {
        # Print any new backend output
        $bOut = Receive-Job -Job $backendJob -ErrorAction SilentlyContinue
        if ($bOut) {
            $bOut | ForEach-Object { Write-Host "  [BACKEND]  $_" -ForegroundColor DarkGreen }
        }
        # Print any new frontend output
        $fOut = Receive-Job -Job $frontendJob -ErrorAction SilentlyContinue
        if ($fOut) {
            $fOut | ForEach-Object { Write-Host "  [FRONTEND] $_" -ForegroundColor DarkCyan }
        }
        Start-Sleep -Milliseconds 500

        # Check if either job died
        if ($backendJob.State -eq "Failed") {
            Write-Host "  Backend crashed. Check output above." -ForegroundColor Red
        }
        if ($frontendJob.State -eq "Failed") {
            Write-Host "  Frontend crashed. Check output above." -ForegroundColor Red
        }
    }
} finally {
    Write-Host ""
    Write-Host "  Stopping servers..." -ForegroundColor Yellow
    Stop-Job  -Job $backendJob  -ErrorAction SilentlyContinue
    Remove-Job -Job $backendJob  -Force -ErrorAction SilentlyContinue
    Stop-Job  -Job $frontendJob -ErrorAction SilentlyContinue
    Remove-Job -Job $frontendJob -Force -ErrorAction SilentlyContinue

    # Kill processes on the ports for good measure
    foreach ($port in @(8000, 3000)) {
        $conn = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
        if ($conn) {
            $pid_ = $conn[0].OwningProcess
            if ($pid_ -gt 4) { Stop-Process -Id $pid_ -Force -ErrorAction SilentlyContinue }
        }
    }
    Write-Host "  Servers stopped." -ForegroundColor Green
}
