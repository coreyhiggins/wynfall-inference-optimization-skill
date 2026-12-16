# Public GitHub bootstrap. Example: .\install.ps1 update
param(
  [string]$Repo = "coreyhiggins/wynfall-inference-optimization-skill",
  [string]$Ref = "main",
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$InstallArgs
)

$ErrorActionPreference = "Stop"

function Fail([string]$Message) {
  Write-Host "error $Message" -ForegroundColor Red
  exit 1
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "git is required. Install Git for Windows." }
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Fail "Node 18+ is required. Install from nodejs.org." }

$nodeMajor = [int]((& node --version).TrimStart("v").Split(".")[0])
if ($nodeMajor -lt 18) { Fail "Node 18+ is required, found $(& node --version)." }

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("wio-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
$url = "https://github.com/$Repo.git"
try {
  # git writes progress to stderr, which PowerShell turns into a terminating error
  # under ErrorActionPreference = Stop. Relax it for the clone only.
  $previous = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  & git clone --depth 1 --branch $Ref $url $tmp 2>&1 | Out-Null
  $cloneCode = $LASTEXITCODE
  $ErrorActionPreference = $previous
  if ($cloneCode -ne 0) { Fail "could not clone $Repo. Check the ref and your connection." }

  if (-not $InstallArgs -or $InstallArgs.Count -eq 0) { $InstallArgs = @("install", "--all") }
  & node (Join-Path $tmp "bin\install.mjs") @InstallArgs
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
  if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}
