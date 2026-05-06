param(
  [string]$BindHost = '127.0.0.1',
  [int]$ApiPort = 8000,
  [int]$UiPort = 5173
)

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$uiDir = Join-Path $projectRoot 'ui'
$venvPython = Join-Path $projectRoot 'venv\Scripts\python.exe'

if (-not (Test-Path $venvPython)) {
  Write-Error "venv Python not found at $venvPython"
  exit 1
}

if (-not (Test-Path (Join-Path $uiDir 'package.json'))) {
  Write-Error "React UI not found at $uiDir"
  exit 1
}

Start-Process powershell -ArgumentList '-NoExit','-Command',"cd '$projectRoot'; & '$venvPython' -m uvicorn api:app --host $BindHost --port $ApiPort --reload"
Start-Process powershell -ArgumentList '-NoExit','-Command',"cd '$uiDir'; npm run dev -- --host $BindHost --port $UiPort"

Write-Host "Started backend on http://$BindHost`:$ApiPort and UI on http://$BindHost`:$UiPort" -ForegroundColor Green
