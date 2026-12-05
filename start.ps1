$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$VenvPip = Join-Path $BackendDir ".venv\Scripts\pip.exe"

Write-Host "[1/4] Kiem tra moi truong Python & Node.js..." -ForegroundColor Cyan
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Khong tim thay Python. Vui long cai dat Python 3.11+."
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    throw "Khong tim thay Node.js. Vui long cai dat Node.js 22+."
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "Dang tao Python virtual environment tai backend\.venv..." -ForegroundColor Yellow
    python -m venv (Join-Path $BackendDir ".venv")
    & $VenvPip install --upgrade pip
    & $VenvPip install -r (Join-Path $BackendDir "requirements.txt")
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Dang cai dat npm packages cho frontend..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    try { npm install } finally { Pop-Location }
}

Write-Host "[2/4] Kiem tra FFmpeg..." -ForegroundColor Cyan
$ffmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpegCmd) {
    Write-Warning "Chua thay ffmpeg trong PATH. Ung dung van khoi dong, nhung can FFmpeg de xu ly video."
}

Write-Host "[3/4] Khoi dong Backend FastAPI (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $BackendDir `
    -PassThru

Start-Sleep -Seconds 2

Write-Host "[4/4] Khoi dong Frontend Vite (http://127.0.0.1:5173)..." -ForegroundColor Cyan
$frontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory $FrontendDir `
    -PassThru

Start-Sleep -Seconds 2
Write-Host ""
Write-Host "VietDub AI da san sang!" -ForegroundColor Green
Write-Host "  Giao dien Web : http://127.0.0.1:5173" -ForegroundColor White
Write-Host "  Backend API   : http://127.0.0.1:8000/docs" -ForegroundColor White
Write-Host ""
Write-Host "Nhan Ctrl+C hoac dong cua so nay de tat ca Backend va Frontend." -ForegroundColor Gray

try {
    Start-Process "http://127.0.0.1:5173"
    Wait-Process -Id $frontendProc.Id
}
finally {
    if ($frontendProc -and -not $frontendProc.HasExited) {
        Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Da tat VietDub AI." -ForegroundColor Yellow
}
