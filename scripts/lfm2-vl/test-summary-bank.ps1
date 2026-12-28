[CmdletBinding()]
param([string]$Verifier)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (!$Verifier) {
    $Verifier = Join-Path $PSScriptRoot 'verify-summary-bank.ps1'
}

$temp = (Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).ProviderPath
$root = Join-Path $temp "candle-summary-bank-$([guid]::NewGuid().ToString('N'))"
$scripts = Join-Path $root 'scripts/lfm2-vl'
$bank = Join-Path $root 'summary_bank.json'
$runner = Join-Path $scripts 'verify-summary-bank.ps1'
$skip = @('.git', '.tools/.secrets', '.venv', 'artifacts', 'downloads', 'models', 'target', '__pycache__')

function New-Group([string[]]$Paths) {
    @{ description = 'Disposable path fixture'; status = 'active'; paths = $Paths }
}

function Assert-Bank([string]$Name, [hashtable]$Groups, [string[]]$Defaults, [string]$Expected, [switch]$Reject) {
    $data = @{
        schema = 'gknome_summary_bank_v2'
        defaults = @{ groups = $Defaults; skip_dirs = $skip; max_kb = 64 }
        groups = $Groups
    }
    $data | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $bank -Encoding utf8
    $failure = $null
    try { $output = (& $runner -Path $bank) -join "`n" }
    catch { $failure = $_.Exception.Message }
    if ($Reject) {
        if ($null -eq $failure -or !$failure.Contains($Expected)) {
            throw "$Name expected refusal containing '$Expected', got '$failure'"
        }
    }
    elseif ($null -ne $failure -or !$output.Contains($Expected) -or !$output.Contains('summary-bank: passed')) {
        throw "$Name expected success containing '$Expected', got '$failure'"
    }
    "passed $Name"
}

New-Item -ItemType Directory -Path $root | Out-Null
try {
    New-Item -ItemType Directory -Path $scripts, (Join-Path $root 'docs'), (Join-Path $root 'models') | Out-Null
    Copy-Item -LiteralPath $Verifier -Destination $runner
    [IO.File]::WriteAllBytes((Join-Path $root 'docs/a.txt'), [byte[]]::new(40KB))
    [IO.File]::WriteAllBytes((Join-Path $root 'docs/b.txt'), [byte[]]::new(40KB))
    [IO.File]::WriteAllBytes((Join-Path $root 'docs/large.txt'), [byte[]]::new(64KB + 1))
    [IO.File]::WriteAllText((Join-Path $root 'models/sample.txt'), 'inert fixture')

    Assert-Bank 'ordinary route' @{ a = (New-Group 'docs/a.txt') } @('a') 'defaults files=1'
    Assert-Bank 'one file in default union' @{
        a = (New-Group 'docs/a.txt'); b = (New-Group '.\./docs//a.txt')
    } @('a','b') 'defaults files=1'
    Assert-Bank 'excluded directory alias' @{
        a = (New-Group './.\models//sample.txt')
    } @('a') 'routes excluded path' -Reject
    Assert-Bank 'duplicate within group' @{
        a = (New-Group @('docs/a.txt','./docs/./a.txt'))
    } @('a') 'repeats' -Reject
    Assert-Bank 'fanout counts every alias' @{
        a = (New-Group 'docs/a.txt'); b = (New-Group './docs/a.txt')
        c = (New-Group '././docs/a.txt'); d = (New-Group 'docs\a.txt')
        e = (New-Group 'docs/./a.txt')
    } @('a') 'fans out to 5 groups' -Reject
    Assert-Bank 'rooted path' @{ a = (New-Group (Join-Path $root 'docs/a.txt')) } @('a') 'stay repo-relative' -Reject
    Assert-Bank 'traversal within root' @{ a = (New-Group 'docs/../docs/a.txt') } @('a') 'stay repo-relative' -Reject
    Assert-Bank 'wildcard path' @{ a = (New-Group 'docs/*.txt') } @('a') 'wildcard path' -Reject
    Assert-Bank 'missing file' @{ a = (New-Group 'docs/missing.txt') } @('a') 'missing or not a file' -Reject
    Assert-Bank 'physical group byte limit' @{ a = (New-Group 'docs/large.txt') } @('a') 'above the 64 KiB ceiling' -Reject
    Assert-Bank 'default union byte limit' @{
        a = (New-Group 'docs/a.txt'); b = (New-Group './docs/b.txt')
    } @('a','b') 'default union is 80 KiB' -Reject
}
finally {
    $resolved = (Resolve-Path -LiteralPath $root).ProviderPath
    if ($resolved -ne $root -or (Split-Path -Parent $resolved) -ne $temp.TrimEnd('\','/')) {
        throw "Unexpected fixture cleanup directory '$resolved'"
    }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
