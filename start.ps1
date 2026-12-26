$ErrorActionPreference = 'Stop'
$backend = Join-Path $PSScriptRoot 'backend'
$frontend = Join-Path $PSScriptRoot 'frontend'
$python = Join-Path $backend '.venv\Scripts\python.exe'
if (!(Test-Path $python) -or !(Test-Path "$frontend\node_modules\vite\bin\vite.js")) {
    throw 'Run setup.ps1 first.'
}
$api = Start-Process -FilePath $python -WorkingDirectory $backend -ArgumentList '-m uvicorn app.main:app --host 127.0.0.1 --port 8000' -WindowStyle Hidden -PassThru
try {
    Push-Location $frontend
    $ready = $false
    for ($i=0; $i -lt 90; $i++) {
        if ($api.HasExited) { throw "Backend failed. Check port 8000 and run uvicorn manually for diagnostics." }
        try {
            $health = Invoke-RestMethod -Uri http://127.0.0.1:8000/api/health -TimeoutSec 60
            if ($health.database_ok) { $ready = $true; break }
        } catch { Start-Sleep -Milliseconds 500 }
    }
    if (!$ready) { throw "Backend startup timed out." }
    Write-Host 'Open http://127.0.0.1:5173 after startup. Press Ctrl+C to stop.'
    node .\node_modules\vite\bin\vite.js --strictPort
} finally {
    Pop-Location
    if (!$api.HasExited) { taskkill.exe /PID $api.Id /T /F | Out-Null }
}
