<#
.SYNOPSIS
    Thin Windows PowerShell wrapper delegating to the cross-platform scripts/start_mlflow.py launcher.
#>
param(
    [int]$Port = 5000,
    [string]$HostAddr = "127.0.0.1",
    [string]$StorageDir = "",
    [string]$MlflowExe = "",
    [int]$Workers = 1,
    [switch]$Background
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Launcher = Join-Path $ScriptDir "start_mlflow.py"

$PyArgs = @($Launcher, "--host", $HostAddr, "--port", "$Port", "--workers", "$Workers")
if (-not [string]::IsNullOrWhiteSpace($StorageDir)) {
    $PyArgs += @("--storage-dir", $StorageDir)
}
if (-not [string]::IsNullOrWhiteSpace($MlflowExe)) {
    $PyArgs += @("--mlflow-exe", $MlflowExe)
}
if ($Background) {
    $PyArgs += "--background"
}

& python @PyArgs
exit $LASTEXITCODE
