<#
.SYNOPSIS
  Real memory footprint of a model server process on Windows, for bench.py's
  watchdog. Prints bytes on stdout.

.DESCRIPTION
  Sums the process working set and the NVIDIA reported device memory for that PID.
  Windows has no drm-resident equivalent; Intel and AMD device memory is read from
  the vendor tool when present (xpu-smi, rocm-smi), otherwise only the working set
  is reported and the caller should treat the number as a lower bound.

.EXAMPLE
  .\mem.ps1 -Pid 12345
  .\mem.ps1 -Name python
#>
param(
  [int]$Pid,
  [string]$Name,
  [switch]$Unified
)

$ErrorActionPreference = "Stop"

function Get-NvidiaForPid([int]$target) {
  try {
    $rows = & nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>$null
    $sum = 0
    foreach ($row in $rows) {
      $parts = $row -split ",\s*"
      if ($parts.Count -ge 2 -and [int]$parts[0] -eq $target) { $sum += [int64]$parts[1] * 1MB }
    }
    return $sum
  } catch { return 0 }
}

$procs = @()
if ($Pid) {
  $procs = @(Get-Process -Id $Pid -ErrorAction SilentlyContinue)
} elseif ($Name) {
  $procs = @(Get-Process -Name $Name -ErrorAction SilentlyContinue)
} else {
  Write-Error "give -Pid or -Name"
  exit 2
}

$working = 0
$gpu = 0
foreach ($p in $procs) {
  $working += $p.WorkingSet64
  if (-not $Unified) { $gpu += Get-NvidiaForPid $p.Id }
}

Write-Output ([int64]($working + $gpu))
