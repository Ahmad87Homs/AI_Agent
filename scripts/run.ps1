<#
.SYNOPSIS
  Start Ollama in Docker, build the agent and connect to it.

.DESCRIPTION
  - starts Docker Desktop if the engine is not running
  - starts the ollama container and pulls the model if needed
  - builds the Rust project (unless -NoBuild)
  - runs the local agent against the containerised Ollama (localhost:11434)

.PARAMETER Model
  Ollama model to use. Defaults to $env:OLLAMA_MODEL or qwen3.5:4b.

.PARAMETER Prompt
  Send a single prompt instead of starting the interactive REPL.

.PARAMETER InContainer
  Run the agent inside Docker instead of on the host.

.PARAMETER NoBuild
  Skip `cargo build` and reuse the existing debug binary.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts/run.ps1

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts/run.ps1 -Prompt "summarize notes.txt"

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts/run.ps1 -Model gemma4:12b -InContainer
#>
param(
    [string]$Model,
    [string]$Prompt,
    [switch]$InContainer,
    [switch]$NoBuild
)

# Continue (not Stop): Windows PowerShell 5.1 turns native stderr lines
# (Docker prints progress and warnings there) into terminating errors.
$ErrorActionPreference = "Continue"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if (-not $Model) {
    $Model = if ($env:OLLAMA_MODEL) { $env:OLLAMA_MODEL } else { "qwen3.5:4b" }
}
$env:OLLAMA_MODEL = $Model
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:AGENT_WORKSPACE = Join-Path $repoRoot "workspace"

function Test-DockerEngine {
    docker info 2>&1 | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Wait-ForDockerEngine {
    if (Test-DockerEngine) { return }

    $desktop = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (-not (Test-Path $desktop)) {
        Write-Host "Docker engine is not running and Docker Desktop was not found." -ForegroundColor Red
        exit 1
    }

    Write-Host "Starting Docker Desktop..."
    Start-Process $desktop

    $deadline = (Get-Date).AddSeconds(180)
    do {
        Start-Sleep -Seconds 5
    } until ((Test-DockerEngine) -or (Get-Date) -gt $deadline)

    if (-not (Test-DockerEngine)) {
        Write-Host "Docker engine did not become ready within 3 minutes." -ForegroundColor Red
        exit 1
    }
}

Write-Host "Checking Docker engine..."
Wait-ForDockerEngine

Write-Host "Starting Ollama and pulling '$Model' if needed..."
& docker compose up -d ollama model-puller
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$puller = & docker compose ps -a -q model-puller
if (-not $puller) {
    Write-Host "The model-puller container was not created." -ForegroundColor Red
    exit 1
}

$waitOutput = & docker wait $puller 2>&1
$pullCode = @(
    $waitOutput | ForEach-Object { "$_" } | Where-Object { $_ -match '^\d+$' }
) | Select-Object -Last 1
if ($pullCode -ne "0") {
    Write-Host "Model pull failed (exit code $pullCode). Recent logs:" -ForegroundColor Red
    & docker compose logs --tail 20 model-puller
    exit 1
}

if ($InContainer) {
    Write-Host "Starting the agent inside Docker (model $Model)..."
    if ($Prompt) {
        & docker compose run --rm agent --model $Model $Prompt
    } else {
        & docker compose run --rm agent --model $Model
    }
    exit $LASTEXITCODE
}

if (-not $NoBuild) {
    Write-Host "Building the agent..."
    & cargo build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$binary = Join-Path $repoRoot "target\debug\ai-agent-rust.exe"
if (-not (Test-Path $binary)) {
    Write-Host "Agent binary not found at $binary. Run without -NoBuild." -ForegroundColor Red
    exit 1
}

Write-Host "Connecting the agent to Ollama at $env:OLLAMA_BASE_URL (model $Model)..."
if ($Prompt) {
    & $binary --model $Model $Prompt
} else {
    & $binary --model $Model
}
exit $LASTEXITCODE
