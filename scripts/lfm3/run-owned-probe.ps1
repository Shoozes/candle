[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Spec,
    [ValidateRange(134217728, 4294967296)][UInt64]$MaxJobMemoryBytes = 2GB
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$invocation = Get-Content -Raw -LiteralPath $Spec | ConvertFrom-Json
$exe = Get-Item -LiteralPath $invocation.executable
if ($exe.PSIsContainer -or ($exe.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
    (Get-FileHash -LiteralPath $exe.FullName -Algorithm SHA256).Hash -ne $invocation.sha256) {
    throw 'The selected LFM3 executable fingerprint differs.'
}
$launcher = Join-Path $PSScriptRoot '../lfm2-vl/run-bounded-oracle.ps1'
$preflight = Join-Path $PSScriptRoot '../lfm2-vl/preflight.ps1'
$directory = Split-Path -Parent $invocation.receipt
$hostState = & $preflight -AsJson -OutputPath (Join-Path $directory 'preflight.json') | ConvertFrom-Json
if (!$hostState.admission.model_processes_absent -or
    !$hostState.admission.physical_memory_probe_complete -or
    !$hostState.admission.commit_probe_complete -or
    $hostState.physical_memory.available_physical_bytes -lt ($MaxJobMemoryBytes + 2GB) -or
    $hostState.committed_memory.headroom_bytes -lt ($MaxJobMemoryBytes + 2GB)) {
    throw 'The LFM3 probe requires an available model lane and Job memory plus 2 GiB host headroom.'
}
$arguments = @{
    FilePath = $exe.FullName
    ArgumentList = [string[]]$invocation.arguments
    WorkingDirectory = $exe.DirectoryName
    ConcurrencyScope = 'Executable'
    TimeoutSeconds = 60
    MaxJobMemoryBytes = $MaxJobMemoryBytes
    EvidencePath = [string]$invocation.receipt
    LogPath = [string]$invocation.log
}
try {
    & $launcher @arguments
}
finally {
    & $preflight -AsJson -OutputPath (Join-Path $directory 'postflight.json') | Out-Null
}
