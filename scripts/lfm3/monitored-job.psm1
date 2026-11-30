Set-StrictMode -Version Latest

function Invoke-Lfm3MonitoredJob {
    param(
        [Parameter(Mandatory)][string]$Launcher,
        [Parameter(Mandatory)][hashtable]$Launch,
        [Parameter(Mandatory)][string]$Directory,
        [Parameter(Mandatory)][string]$PlanSha256,
        [Parameter(Mandatory)][long]$CeilingBytes,
        [Parameter(Mandatory)][scriptblock]$ReadGpu
    )

    $ErrorActionPreference = 'Stop'
    $eventName = 'Local\CandleLfm2VlOracleStop-' + [Guid]::NewGuid().ToString('N')
    $created = $false
    $stop = [Threading.EventWaitHandle]::new($false, [Threading.EventResetMode]::ManualReset, $eventName, [ref]$created)
    $owned = $null
    $samples = [Collections.Generic.List[object]]::new()
    try {
        if (!$created) { throw 'Could not create the owned CUDA stop event' }
        $Launch.StopEventName = $eventName
        $owned = Start-ThreadJob -ArgumentList $Launcher, $Launch -ScriptBlock {
            param($Launcher, $Options)
            $ErrorActionPreference = 'Stop'
            & $Launcher @Options
        }
        while ($owned.State -in 'Running', 'NotStarted') {
            $sample = & $ReadGpu
            $samples.Add([ordered]@{observed_at_utc = $sample.observed_at_utc; used_bytes = $sample.used_bytes})
            if ($sample.used_bytes -gt $CeilingBytes) {
                [void]$stop.Set()
                [ordered]@{
                    plan_sha256 = $PlanSha256
                    observed_at_utc = $sample.observed_at_utc
                    used_bytes = $sample.used_bytes
                    ceiling_bytes = $CeilingBytes
                } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Directory 'vram-stop.json') -Encoding utf8NoBOM
                throw 'Sampled VRAM crossed the CUDA stop ceiling'
            }
            Start-Sleep -Milliseconds 350
        }
        Receive-Job -Job $owned -ErrorAction Stop | Out-Null
        if ($owned.State -ne 'Completed') { throw "Owned CUDA launcher ended in state $($owned.State)" }
    }
    finally {
        try {
            if ($null -ne $owned) {
                if ($owned.State -in 'Running', 'NotStarted') { [void]$stop.Set() }
                $null = Wait-Job -Job $owned -Timeout 45
                if ($owned.State -notin 'Completed', 'Failed', 'Stopped') {
                    throw 'Owned CUDA launcher has no terminal status after the stop request'
                }
                Remove-Job -Job $owned
            }
        }
        finally {
            $stop.Dispose()
            ConvertTo-Json -InputObject ($samples.ToArray()) -Depth 3 |
                Set-Content -LiteralPath (Join-Path $Directory 'gpu-samples.json') -Encoding utf8NoBOM
        }
    }
    return $samples.ToArray()
}

Export-ModuleMember -Function Invoke-Lfm3MonitoredJob
