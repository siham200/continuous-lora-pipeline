
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$WorkerScript = Join-Path $ProjectRoot "src\worker\gpu_worker.py"
$LogDirectory = Join-Path $ProjectRoot "logs"

New-Item -ItemType Directory -Force -Path $LogDirectory | Out-Null

$StartupLog = Join-Path $LogDirectory "worker_startup.log"

function Write-StartupLog {
    param([string]$Message)

    $Line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $Message"
    Add-Content -Path $StartupLog -Value $Line -Encoding UTF8
}

try {
    Set-Location $ProjectRoot

    Write-StartupLog "Démarrage du script Windows GPU Worker."
    Write-StartupLog "Projet : $ProjectRoot"

    if (-not (Test-Path $PythonExe)) {
        throw "Python introuvable : $PythonExe"
    }

    if (-not (Test-Path $WorkerScript)) {
        throw "GPU Worker introuvable : $WorkerScript"
    }

    Write-StartupLog "Lancement du GPU Worker."

    & $PythonExe $WorkerScript

    $ExitCode = $LASTEXITCODE
    Write-StartupLog "GPU Worker terminé. Code : $ExitCode"

    exit $ExitCode
}
catch {
    Write-StartupLog "ERREUR : $($_.Exception.Message)"
    exit 1
}
