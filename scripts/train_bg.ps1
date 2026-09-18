# Start a detached training run on the Windows box.
#
#   .\scripts\train_bg.ps1 -Config configs\baseline_cnn.yaml -Name baseline-01
#
# Windows OpenSSH gives a PowerShell session with no tmux, so a run started over
# SSH would die with the connection. Start-Process detaches it and stdout goes to
# runs\<name>\train.log; follow it with:
#
#   Get-Content runs\<name>\train.log -Wait

param(
    [Parameter(Mandatory = $true)][string]$Config,
    [Parameter(Mandatory = $true)][string]$Name,
    [string]$CondaEnv = "gowho"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$runDir = Join-Path $repoRoot "runs\$Name"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

$log = Join-Path $runDir "train.log"
$err = Join-Path $runDir "train.err"

if (Test-Path $log) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    Move-Item $log (Join-Path $runDir "train.$stamp.log")
}

$python = (Get-Command python).Source
Write-Host "env    : $CondaEnv ($python)"
Write-Host "config : $Config"
Write-Host "log    : $log"

$process = Start-Process -FilePath $python `
    -ArgumentList "-m", "gowho.cli", "train", "--config", $Config, "--set", "run.name=$Name" `
    -WorkingDirectory $repoRoot `
    -RedirectStandardOutput $log `
    -RedirectStandardError $err `
    -NoNewWindow -PassThru

$process.Id | Out-File (Join-Path $runDir "train.pid")
Write-Host ""
Write-Host "started pid $($process.Id). follow with:"
Write-Host "  Get-Content `"$log`" -Wait"
Write-Host "stop with:"
Write-Host "  Stop-Process -Id $($process.Id)"
