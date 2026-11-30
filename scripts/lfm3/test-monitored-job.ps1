#requires -Version 7.4
[CmdletBinding()]
param([Parameter(Mandatory)][string]$EvidenceDirectory)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Import-Module -Name (Join-Path $PSScriptRoot 'monitored-job.psm1')
$launcher = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../lfm2-vl/run-bounded-oracle.ps1'))
$shell = Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe'
if (Test-Path -LiteralPath $EvidenceDirectory) { throw 'Use a fresh fixture evidence directory' }
$root = (New-Item -ItemType Directory -Path $EvidenceDirectory).FullName
$cases = @(
    @{name = 'success'; exit_code = 0; reason = 'exited'; error = ''},
    @{name = 'child-error'; exit_code = 23; reason = 'exited'; error = 'exited with code 23'},
    @{name = 'vram-stop'; exit_code = 130; reason = 'stop_requested'; error = 'crossed the CUDA stop ceiling'},
    @{name = 'sample-error'; exit_code = 130; reason = 'stop_requested'; error = 'fixture sample failed'}
)
$results = foreach ($case in $cases) {
    $directory = (New-Item -ItemType Directory -Path (Join-Path $root $case.name)).FullName
    $log = Join-Path $directory 'job.log'
    $terminal = Join-Path $directory 'job.json'
    $pause = if ($case.reason -eq 'exited') { '1700' } else { '20000' }
    $exitCode = if ($case.reason -eq 'exited') { $case.exit_code } else { 0 }
    $command = "[Console]::WriteLine('fixture-started')`nStart-Sleep -Milliseconds $pause`nexit $exitCode"
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
    $launch = @{
        FilePath = $shell; ArgumentList = @('-NoProfile', '-NonInteractive', '-EncodedCommand', $encoded)
        WorkingDirectory = $directory; EvidencePath = $terminal; LogPath = $log; ConcurrencyScope = 'Executable'
        TimeoutSeconds = 25; MaxJobMemoryBytes = 512MB
    }
    $ready = {
        $started = (Test-Path -LiteralPath $log) -and ((Get-Content -LiteralPath $log -Raw) -match 'fixture-started')
        if ($started -and $case.name -eq 'sample-error') { throw 'fixture sample failed' }
        $bytes = if ($started -and $case.name -eq 'vram-stop') { 17GB } else { 1GB }
        @{observed_at_utc = [DateTimeOffset]::UtcNow.ToString('O'); used_bytes = $bytes}
    }.GetNewClosure()
    $failure = ''
    try {
        $null = Invoke-Lfm3MonitoredJob -Launcher $launcher -Launch $launch -Directory $directory -PlanSha256 ('a' * 64) `
            -CeilingBytes 16GB -ReadGpu $ready
    }
    catch { $failure = $_.Exception.Message }
    if ($failure -notlike "*$($case.error)*" -or ($case.error -eq '' -and $failure -ne '')) {
        throw "$($case.name) monitor outcome differs: $failure"
    }
    $receipt = Get-Content -LiteralPath $terminal -Raw | ConvertFrom-Json
    $samples = @(Get-Content -LiteralPath (Join-Path $directory 'gpu-samples.json') -Raw | ConvertFrom-Json)
    if ($receipt.child_exit_code -ne $case.exit_code -or $receipt.termination_reason -ne $case.reason -or
        !$receipt.pid_absent_after_cleanup -or !$receipt.assigned_before_resume -or !$samples.Count -or
        (Get-Process -Id $receipt.pid -ErrorAction SilentlyContinue) -or (Get-Job)) {
        throw "$($case.name) did not preserve its owned terminal, samples, or cleanup"
    }
    $stop = Join-Path $directory 'vram-stop.json'
    if ($case.name -eq 'vram-stop') {
        $trigger = Get-Content -LiteralPath $stop -Raw | ConvertFrom-Json
        if ($trigger.used_bytes -ne 17GB -or $trigger.observed_at_utc -ne @($samples)[-1].observed_at_utc) {
            throw 'The triggering sample was not retained'
        }
    }
    elseif (Test-Path -LiteralPath $stop) { throw 'Unexpected GPU stop record' }
    [ordered]@{case = $case.name; child_exit = $receipt.child_exit_code; terminal = $receipt.termination_reason; cleaned = $true}
}
ConvertTo-Json -InputObject ([ordered]@{fixture_root = $root; cases = @($results)}) -Depth 4
