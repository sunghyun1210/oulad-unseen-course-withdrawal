# Shows progress of the running experiment. Usage (PowerShell, project folder):  .\tools\progress.ps1
# Add -Watch to refresh every 30 seconds (Ctrl+C to stop).
param([switch]$Watch, [string]$Prefix = "tuned", [int]$Total = 48)

$root = Split-Path -Parent $PSScriptRoot
do {
    $done = (Get-ChildItem "$root\cache\ext" -Filter "${Prefix}_*.parquet" -ErrorAction SilentlyContinue | Measure-Object).Count
    $log = "$root\results\ext_$Prefix.log"
    $py = (Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count
    $failed = if (Test-Path $log) { (Select-String -Path $log -Pattern "FAILED" | Measure-Object).Count } else { 0 }
    $first = if ($done -gt 0) { (Get-ChildItem "$root\cache\ext" -Filter "${Prefix}_*.parquet" | Sort-Object LastWriteTime | Select-Object -First 1).LastWriteTime } else { $null }
    $started = if (Test-Path $log) { (Get-Item $log).CreationTime } else { $null }
    Clear-Host
    "{0}  [{1}]" -f (Get-Date -Format "HH:mm:ss"), $Prefix
    "finished jobs : $done / $Total  ({0:P0})" -f ($done / $Total)
    "failed        : $failed"
    "python procs  : $py   (0 means nothing is running)"
    if ($done -gt 0 -and $started) {
        $mins = ((Get-Date) - $started).TotalMinutes
        $eta = $mins / $done * ($Total - $done)
        "elapsed       : {0:N0} min   estimated remaining: {1:N0} min" -f $mins, $eta
    }
    if (Test-Path $log) { ""; "last log lines:"; Get-Content $log -Tail 3 }
    if ($Watch) { Start-Sleep 30 }
} while ($Watch)
