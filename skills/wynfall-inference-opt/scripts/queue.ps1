<#
.SYNOPSIS
  Serialized experiment queue for Windows. Runs bench.py on each config in order,
  one GPU job at a time across all callers on this machine.

.EXAMPLE
  .\queue.ps1 ctl-a cand ctl-b
  .\queue.ps1 cand -BenchFlags "--long 131072"

.EXAMPLE
  # Detached: survives closing the terminal
  Start-Process pwsh -ArgumentList "-NoProfile","-File","$PWD\queue.ps1","cand" -WindowStyle Hidden
#>
param(
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$Names,
  [string]$Python = "python",
  [string]$BenchFlags = "",
  [string]$Lock = "$env:TEMP\inference-hillclimb.lock"
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Names -or $Names.Count -eq 0) {
  Write-Error "usage: queue.ps1 NAME [NAME...]"
  exit 2
}

# Exclusive lock. Retry until acquired, or fail after an hour.
$deadline = (Get-Date).AddHours(1)
$stream = $null
while (-not $stream) {
  try {
    $stream = [System.IO.File]::Open($Lock, "OpenOrCreate", "ReadWrite", "None")
  } catch {
    if ((Get-Date) -gt $deadline) { Write-Error "could not acquire $Lock"; exit 3 }
    Start-Sleep -Seconds 2
  }
}

$start = Get-Date
$failed = 0
try {
  foreach ($name in $Names) {
    Write-Host ("[{0}] start {1}" -f (Get-Date -Format HH:mm:ss), $name)
    $log = "runs-$name.log"
    $argsList = @("$here\bench.py", "run", "configs\$name.json")
    if ($BenchFlags) { $argsList += $BenchFlags.Split(" ") }
    & $Python @argsList *> $log
    $code = $LASTEXITCODE
    if ($code -ne 0) { $failed++ }
    $tail = (Get-Content $log -Tail 4 -ErrorAction SilentlyContinue) -join " "
    Write-Host ("[{0}] done {1} (exit {2}): {3}" -f (Get-Date -Format HH:mm:ss), $name, $code, $tail.Substring(0, [Math]::Min(220, $tail.Length)))
  }
} finally {
  $stream.Close()
  $stream.Dispose()
}

$secs = [int]((Get-Date) - $start).TotalSeconds
Write-Host "QUEUE_DONE $($Names -join ' ') in ${secs}s, failures: $failed"
exit $failed
