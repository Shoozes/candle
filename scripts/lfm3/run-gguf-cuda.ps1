#requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Plan,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{64}$')][string]$PlanSha256,
    [Parameter(Mandatory)][string]$CudaRuntime,
    [Parameter(Mandatory)][string]$RunDirectory,
    [ValidatePattern('^[a-f0-9]{64}$')][string]$WorkerApprovalSha256,
    [string]$WorkerClassifier,
    [switch]$PrepareOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-Sha256([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Read-Gpu {
    $query = [Diagnostics.ProcessStartInfo]::new($smi)
    $query.UseShellExecute = $false
    $query.CreateNoWindow = $true
    $query.RedirectStandardOutput = $true
    foreach ($argument in @('--id', $p.device.uuid, '--query-gpu=name,uuid,driver_version,memory.used,memory.free',
            '--format=csv,noheader,nounits')) {
        $query.ArgumentList.Add($argument)
    }
    $probe = [Diagnostics.Process]::Start($query)
    try {
        $output = $probe.StandardOutput.ReadToEndAsync()
        if (!$probe.WaitForExit(5000)) {
            $probe.Kill()
            [void]$probe.WaitForExit(5000)
            throw 'Timed out sampling the pinned GPU'
        }
        $parts = $output.GetAwaiter().GetResult().Trim().Split(',').Trim()
        if ($probe.ExitCode -ne 0 -or $parts.Count -ne 5 -or $parts[0] -cne $p.device.name -or
            $parts[1] -cne $p.device.uuid -or $parts[2] -cne $p.device.driver_version -or
            $parts[3] -notmatch '^\d{1,8}$' -or $parts[4] -notmatch '^\d{1,8}$') {
            throw 'GPU identity or memory counters differ'
        }
        [ordered]@{observed_at_utc = [DateTimeOffset]::UtcNow.ToString('O'); used_bytes = [long]$parts[3] * 1MB;
            free_bytes = [long]$parts[4] * 1MB}
    }
    finally {
        $probe.Dispose()
    }
}

$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$scanner = Join-Path $repo 'scripts/lfm2-vl/preflight.ps1'
$monitor = Join-Path $PSScriptRoot 'monitored-job.psm1'
$Plan = (Resolve-Path -LiteralPath $Plan).ProviderPath
$CudaRuntime = (Resolve-Path -LiteralPath $CudaRuntime).ProviderPath
$RunDirectory = (Resolve-Path -LiteralPath $RunDirectory).ProviderPath
$PlanSha256 = $PlanSha256.ToLowerInvariant()
$python = (Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
Push-Location -LiteralPath $repo
try {
    $prepared = & $python -B -m tools.lfm3.prepare_device_run --plan $Plan --plan-sha256 $PlanSha256 --cuda-runtime $CudaRuntime
    if ($LASTEXITCODE -ne 0) { throw 'The frozen GGUF CUDA launch inputs did not verify' }
    $p = $prepared | ConvertFrom-Json -AsHashtable
    if (!(Test-Path -LiteralPath $RunDirectory -PathType Container)) { throw 'Use an existing run directory' }

    $attempt = Join-Path $RunDirectory 'inference'
    $approvalPath = Join-Path $RunDirectory 'worker-approval.json'
    if ([bool]$WorkerApprovalSha256 -ne [bool]$WorkerClassifier) {
        throw 'Supply both the worker approval digest and the selected classifier, or omit both'
    }
    if ($WorkerApprovalSha256) {
        $WorkerApprovalSha256 = $WorkerApprovalSha256.ToLowerInvariant()
        $WorkerClassifier = (Resolve-Path -LiteralPath $WorkerClassifier).ProviderPath
        $approval = Get-Content -LiteralPath $approvalPath -Raw | ConvertFrom-Json -AsHashtable
        if ((Get-Sha256 $approvalPath) -cne $WorkerApprovalSha256 -or
            $approval.schema -cne 'candle.lfm3.cpu-worker-approval.v1' -or
            $approval.scope -cne 'verified-genace-python-only' -or $approval.plan_sha256 -cne $PlanSha256 -or
            (Get-Sha256 $WorkerClassifier) -cne $approval.classifier_sha256) {
            throw 'Worker approval or classifier identity differs for this CUDA plan'
        }
    }
    if ($PrepareOnly) {
        [ordered]@{status = 'inputs-verified'; plan_sha256 = $PlanSha256; attempt = $attempt;
            attempt_exists = (Test-Path -LiteralPath $attempt)} | ConvertTo-Json
        return
    }
    if (Test-Path -LiteralPath $attempt) { throw 'Keep the existing CUDA attempt and use a fresh run directory' }
    Import-Module -Name $monitor
    $stage = Join-Path $RunDirectory ('.cuda-admission-' + [Guid]::NewGuid().ToString('N'))
    $null = New-Item -ItemType Directory -Path $stage
    try {
        $preflightPath = Join-Path $stage 'preflight.json'
        $hostReport = & $scanner -AsJson -OutputPath $preflightPath | ConvertFrom-Json -AsHashtable
        $available = $hostReport.physical_memory.available_physical_bytes
        $headroom = $hostReport.committed_memory.headroom_bytes
        $admission = $hostReport.admission
        $floor = $p.limits.max_job_memory_bytes + $p.limits.host_reserve_bytes
        if ($hostReport.schema -cne 'candle-lfm2-vl-resource-preflight-v1' -or
            $admission.llama_processes_absent -ne $true -or $admission.model_processes_absent -ne $true -or
            $admission.build_processes_absent -ne $true -or $admission.physical_memory_probe_complete -ne $true -or
            $admission.commit_probe_complete -ne $true -or $available -isnot [long] -or $headroom -isnot [long] -or
            $available -lt $floor -or $headroom -lt $floor) {
            throw 'CUDA host lacks verified memory floors or has a competing native workload'
        }
        $verified = @()
        if ($admission.status -cne 'review' -or !$admission.quiet_host -or !$admission.python_processes_absent -or
            $hostReport.python_processes.Count) {
            if (!$WorkerClassifier -or $admission.status -cne 'blocked' -or $admission.quiet_host -or
                $admission.python_processes_absent -or !$hostReport.python_processes.Count) {
                throw 'Stock CUDA admission refused and no verified GenAce worker exception applies'
            }
            if ((Get-Sha256 $WorkerClassifier) -cne $approval.classifier_sha256) {
                throw 'The selected GenAce classifier changed before admission'
            }
            . $WorkerClassifier
            $result = Get-GenAceAdmission $hostReport $p.limits.max_job_memory_bytes
            $verified = @($result.verified_genace | Sort-Object pid)
            $observed = @($hostReport.python_processes | Sort-Object pid)
            if ($result.allowed -ne $true -or $result.rejected_python.Count -or $observed.Count -ne $verified.Count) {
                throw 'Unverified Python workers in the CUDA census'
            }
            for ($i = 0; $i -lt $observed.Count; $i++) {
                $worker = $verified[$i]
                $process = $observed[$i]
                if ($process.name -ine 'python' -or $process.pid -ne $worker.pid -or
                    $process.parent_pid -ne $worker.parent_pid -or $process.path -ine $worker.executable -or
                    [DateTimeOffset]$process.started_at_utc -ne [DateTimeOffset]$worker.started_at_utc) {
                    throw 'GenAce proof differs from the launch-time Python census'
                }
            }
            [ordered]@{
                schema = 'candle.lfm3.cpu-worker-admission.v1'
                plan_sha256 = $PlanSha256
                classifier_sha256 = $approval.classifier_sha256
                approval_sha256 = $WorkerApprovalSha256
                preflight_sha256 = Get-Sha256 $preflightPath
                verified_at_utc = [DateTimeOffset]::UtcNow.ToString('O')
                admitted = $true
                refusals = @()
                workers = $verified
            } | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $stage 'worker-admission.json') -Encoding utf8NoBOM
        }
        $smi = (Get-Command nvidia-smi.exe -CommandType Application | Select-Object -First 1).Source
        $gpu = Read-Gpu
        if ($gpu.free_bytes -lt $p.limits.min_gpu_free_bytes -or $gpu.used_bytes -ge $p.limits.max_gpu_used_bytes) {
            throw 'Pinned GPU memory admission refused'
        }
        $live = @(Get-Process -ErrorAction SilentlyContinue | Where-Object ProcessName -Match '(?i)python' | Sort-Object Id)
        if ($live.Count -ne $verified.Count) { throw 'The Python worker census changed after preflight' }
        for ($i = 0; $i -lt $live.Count; $i++) {
            if ($live[$i].Id -ne $verified[$i].pid -or $live[$i].Path -ine $verified[$i].executable -or
                $live[$i].StartTime.ToUniversalTime().Ticks -ne ([DateTimeOffset]$verified[$i].started_at_utc).UtcTicks) {
                throw 'A verified Python worker changed before launch'
            }
        }
        $age = ([DateTimeOffset]::UtcNow - [DateTimeOffset]$hostReport.generated_at_utc).TotalSeconds
        if ($age -lt 0 -or $age -gt $p.limits.max_preflight_age_seconds) { throw 'CUDA preflight expired' }
        [IO.Directory]::Move($stage, $attempt)
    }
    finally {
        if (Test-Path -LiteralPath $stage) {
            foreach ($name in @('preflight.json', 'worker-admission.json')) {
                $path = Join-Path $stage $name
                if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
            }
            Remove-Item -LiteralPath $stage
        }
    }

    $jobFile = Join-Path $attempt 'job.json'
    $logFile = Join-Path $attempt 'job.log'
    [ordered]@{plan_sha256 = $PlanSha256; runner_sha256 = (Get-Sha256 $PSCommandPath);
        monitor_sha256 = (Get-Sha256 $monitor); preflight_script_sha256 = (Get-Sha256 $scanner)} |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $attempt 'runner.json') -Encoding utf8NoBOM
    $settings = @{Path = "$(Split-Path -Parent $CudaRuntime);$env:Path"; CUDA_VISIBLE_DEVICES = $p.device.uuid;
        HF_HUB_OFFLINE = '1'; RAYON_NUM_THREADS = '2'}
    $previous = @{}
    try {
        foreach ($name in $settings.Keys) {
            $previous[$name] = [Environment]::GetEnvironmentVariable($name)
            [Environment]::SetEnvironmentVariable($name, $settings[$name])
        }
        $launch = @{
            FilePath = $p.executable.path; ArgumentList = [string[]]$p.arguments; WorkingDirectory = $p.working_directory
            ConcurrencyScope = 'Executable'; TimeoutSeconds = $p.limits.timeout_seconds
            MaxJobMemoryBytes = $p.limits.max_job_memory_bytes; EvidencePath = $jobFile; LogPath = $logFile
        }
        $samples = @(Invoke-Lfm3MonitoredJob -Launcher $p.launcher.path -Launch $launch -Directory $attempt `
            -PlanSha256 $PlanSha256 -CeilingBytes $p.limits.max_gpu_used_bytes -ReadGpu (${function:Read-Gpu}.GetNewClosure()))
    }
    finally {
        foreach ($name in $previous.Keys) { [Environment]::SetEnvironmentVariable($name, $previous[$name]) }
        & $scanner -AsJson -OutputPath (Join-Path $attempt 'postflight.json') | Out-Null
    }

    $job = Get-Content -LiteralPath $jobFile -Raw | ConvertFrom-Json -AsHashtable
    $start = [DateTimeOffset]$job.started_at_utc
    $end = [DateTimeOffset]$job.ended_at_utc
    $inJob = @($samples | Where-Object { $start -le [DateTimeOffset]$_.observed_at_utc -and [DateTimeOffset]$_.observed_at_utc -le $end })
    $observations = [ordered]@{
        schema = 'candle.lfm3.device-run-observations.v1'; plan_sha256 = $PlanSha256; job_sha256 = (Get-Sha256 $jobFile)
        device = $p.device; pid = $job.pid; device_memory_samples = $inJob
        preflight = [ordered]@{
            observed_at_utc = ([DateTimeOffset]$hostReport.generated_at_utc).ToString('O')
            available_physical_bytes = $available; commit_headroom_bytes = $headroom; gpu_free_bytes = $gpu.free_bytes
            gpu_sampled_at_utc = $gpu.observed_at_utc; host_report_sha256 = (Get-Sha256 (Join-Path $attempt 'preflight.json'))
        }
    }
    $workerProof = Join-Path $attempt 'worker-admission.json'
    if (Test-Path -LiteralPath $workerProof) {
        $observations['worker_admission_sha256'] = Get-Sha256 $workerProof
        $observations['worker_approval_sha256'] = $WorkerApprovalSha256
    }
    $observationsFile = Join-Path $attempt 'observations.json'
    $observations | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $observationsFile -Encoding utf8NoBOM
    $parity = Join-Path $attempt 'parity.json'
    & $python -B -m tools.lfm3.verify_device_run verify --plan $Plan --plan-sha256 $PlanSha256 --job $jobFile `
        --log $logFile --observations $observationsFile --output $parity
    if ($LASTEXITCODE -ne 0) { throw "CUDA result verification failed with exit $LASTEXITCODE" }
}
finally {
    Pop-Location
}
