#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "==> Bootstrapping Autonomous Continuous Training & Feature Store Platform" -ForegroundColor Cyan

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$uvExe = if ($uvCmd) { $uvCmd.Source } else { Join-Path $env:USERPROFILE ".local\bin\uv.exe" }
if (-not (Test-Path $uvExe)) {
    throw "uv not found. Install uv first: powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`""
}

Write-Host "[1/6] Syncing Python 3.12 virtual environment..."
& $uvExe sync --python 3.12

Write-Host "[2/6] Starting core infrastructure containers (Postgres, Redis, MinIO, Kafka, Schema Registry, MLflow)..."
docker compose up -d postgres redis minio minio-init kafka kafka-init schema-registry mlflow

Write-Host "[3/6] Waiting for MLflow & Schema Registry health endpoints..."
for ($i = 0; $i -lt 30; $i++) {
    try {
        $mlflowResp = Invoke-WebRequest -Uri "http://localhost:5000/health" -UseBasicParsing -TimeoutSec 2
        $srResp = Invoke-WebRequest -Uri "http://localhost:8081/subjects" -UseBasicParsing -TimeoutSec 2
        if ($mlflowResp.StatusCode -eq 200 -and $srResp.StatusCode -eq 200) { break }
    }
    catch {
        Start-Sleep -Seconds 2
    }
}

Write-Host "[3b/6] Registering Kafka JSON Schema contracts (BACKWARD compatibility)..."
& $uvExe run python -m mlops_common.schema_registry

Write-Host "[4/6] Generating baseline historical dataset -> MinIO Parquet + Postgres..."
& $uvExe run python -m data_sim.generate_historical --mode baseline --write-postgres

Write-Host "[5/6] Applying Feast feature definitions & materializing to Redis..."
Push-Location feature_repo
try {
    & $uvExe run feast apply
    $ts = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    & $uvExe run feast materialize-incremental $ts
}
finally {
    Pop-Location
}

Write-Host "[6/6] Compiling KFP v2 pipeline & training initial @champion v1..."
& $uvExe run python -m pipelines.runner --reason bootstrap

Write-Host "==> Bootstrap complete! Start app services with: docker compose --profile app up -d" -ForegroundColor Green

