$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot 'backend\.venv\Scripts\python.exe'
    if (!(Test-Path $python)) {
        $base = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python314\python.exe'
        if (Test-Path $base) { & $base -m venv backend\.venv }
        else { py -3.14 -m venv backend\.venv }
        if ($LASTEXITCODE) { throw 'Install Python 3.14 x64 and retry.' }
    }
    & $python -m pip install --disable-pip-version-check -r backend\requirements-dev.txt
    if ($LASTEXITCODE) { throw 'Python dependency installation failed.' }
    & $python -m pip check
    if ($LASTEXITCODE) { throw 'Broken Python dependencies.' }
    Set-Location frontend
    npm.cmd ls --depth=0
    if ($LASTEXITCODE) {
        npm.cmd ci --no-audit --no-fund
        if ($LASTEXITCODE) { throw 'Frontend installation failed.' }
    }
    $wasm = 'public\mediapipe\wasm'
    New-Item -ItemType Directory -Force -Path $wasm,'public\models' | Out-Null
    Copy-Item 'node_modules\@mediapipe\tasks-vision\wasm\vision_wasm*' -Destination $wasm
    $models = @{
        'hand_landmarker/hand_landmarker' = 'FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1'
        'face_landmarker/face_landmarker' = '64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF'
        'pose_landmarker/pose_landmarker_lite' = '59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A'
    }
    foreach ($key in $models.Keys) {
        $name = $key.Split('/')[-1] + '.task'
        $file = Join-Path 'public\models' $name
        if (!(Test-Path $file)) {
            Invoke-WebRequest -UseBasicParsing -Uri "https://storage.googleapis.com/mediapipe-models/$key/float16/1/$name" -OutFile "$file.part"
            if ((Get-FileHash "$file.part").Hash -ne $models[$key]) { throw "Unexpected checksum for $name" }
            Move-Item -LiteralPath "$file.part" -Destination $file
        }
    }
    npm.cmd run build
    if ($LASTEXITCODE) { throw 'Frontend build failed.' }
} finally { Pop-Location }
