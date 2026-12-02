#requires -Version 7.4
[CmdletBinding()]
param([Parameter(Mandatory)][ValidateSet('Probe','Job')][string]$Action)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json -AsHashtable
$device = $request.device
$smi = $request.nvidia_smi

function Invoke-NvidiaQuery([string[]]$Arguments) {
    $start = [Diagnostics.ProcessStartInfo]::new($smi)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($argument in @('--id', $device.uuid) + $Arguments + '--format=csv,noheader,nounits') {
        $start.ArgumentList.Add($argument)
    }
    $probe = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $probe.StandardOutput.ReadToEndAsync()
        $stderr = $probe.StandardError.ReadToEndAsync()
        if (!$probe.WaitForExit(5000)) {
            $probe.Kill()
            if (!$probe.WaitForExit(5000)) { throw 'GPU probe did not release' }
            throw 'Timed out reading the selected GPU'
        }
        if ($probe.ExitCode -ne 0 -or $stderr.GetAwaiter().GetResult().Trim()) { throw 'GPU query failed' }
        $stdout.GetAwaiter().GetResult().Trim()
    }
    finally { $probe.Dispose() }
}

function Read-Gpu {
    $row = (Invoke-NvidiaQuery @('--query-gpu=name,uuid,driver_version,memory.total,memory.used,memory.free')).Split(',').Trim()
    if ($row.Count -ne 6 -or $row[0] -cne $device.name -or $row[1] -cne $device.uuid -or
        $row[2] -cne $device.driver -or @($row[3..5] | Where-Object { $_ -notmatch '^\d{1,8}$' }).Count) {
        throw 'GPU identity or memory sample differs from the reviewed device'
    }
    [ordered]@{
        observed_at_utc = [DateTimeOffset]::UtcNow.ToString('O')
        total_bytes = [long]$row[3] * 1MB; used_bytes = [long]$row[4] * 1MB; free_bytes = [long]$row[5] * 1MB
    }
}

if ($Action -eq 'Probe') {
    $sample = Read-Gpu
    $compute = Invoke-NvidiaQuery @('--query-compute-apps=pid')
    $rows = @($compute -split '\r?\n' | Where-Object { $_ })
    if (@($rows | Where-Object { $_ -notmatch '^[1-9]\d*$' }).Count) {
        throw 'The selected GPU returned an unusable compute census'
    }
    $sample.compute_clients = @($rows | ForEach-Object {
        $process = Get-Process -Id ([int]$_) -ErrorAction Stop
        if (!$process.Path -or !$process.StartTime) { throw 'GPU client identity is unavailable' }
        [ordered]@{pid = $process.Id; path = $process.Path; started_at_utc = $process.StartTime.ToUniversalTime().ToString('O')}
    })
    $sample | ConvertTo-Json -Compress
    return
}

$child = $request.child
$directory = $request.directory
Import-Module -Name (Join-Path $PSScriptRoot '../lfm3/monitored-job.psm1')
$launch = @{
    FilePath = $child.executable; ArgumentList = [string[]]$child.arguments
    WorkingDirectory = $child.working_directory; ConcurrencyScope = 'Name'
    TimeoutSeconds = $child.timeout_seconds; MaxJobMemoryBytes = $child.max_job_memory_bytes
    EvidencePath = $child.evidence; LogPath = $child.combined_log
}
Invoke-Lfm3MonitoredJob -Launcher (Join-Path $PSScriptRoot 'run-bounded-oracle.ps1') -Launch $launch `
    -Directory $directory -PlanSha256 $request.packet_sha256 -CeilingBytes $request.ceiling_bytes -ReadGpu ${function:Read-Gpu} | Out-Null
