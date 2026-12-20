param(
    [int]$TargetPid,
    [string]$Out,
    [string]$StopFile
)
$ErrorActionPreference = "SilentlyContinue"
while (-not (Test-Path $StopFile)) {
    $ts = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $rows = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
        Where-Object { $_.Name -like ("pid_{0}_*" -f $TargetPid) }
    $ded = 0.0
    $shr = 0.0
    if ($rows) {
        $ded = ($rows | Measure-Object -Property DedicatedUsage -Sum).Sum
        $shr = ($rows | Measure-Object -Property SharedUsage -Sum).Sum
    }
    Add-Content -Path $Out -Value ("{0},{1:F2},{2:F2}" -f $ts, ($ded / 1MB), ($shr / 1MB))
    Start-Sleep -Milliseconds 100
}
