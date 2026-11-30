# run_gpu_pca.ps1 — experiment 8: PCA of the series' train-portion descriptors fed to
# 6a as a static token (Handoffs/2026-11-26_plan_GPU_PCA_series.md).
#
# Usage (from Agent_Test/, in a PowerShell window of its own; series_pca.py run first):
#   .\run_gpu_pca.ps1 -Python <path to the env's python.exe>
#
# All runs: 6a = full scope (R3), seq 2000, patches 128/64, MSE, --demean, plus:
#   8a          --static static_pca_r3.csv                       (seed 42)
#   8p          8a with the table rows permuted between series   (placebo)
#   8r          --static static_raw_r3.csv (62 descriptors, no PCA)
#   8b          8a, leave-buildings-out (no 1_1_4 / 3_1_3; LBO fit of the PCA)
#   8a          seeds 43 and 44 -> 3 seeds against the 3 of 6a
#   8p          seeds 43 and 44 (extra, after the plan's runs: placebo over 3 seeds)
# Everything goes to results/pca_series_2026-11/ (runs/, metrics.csv, this log) and
# patchtst/checkpoints/pca_series_2026-11/. Finished runs are skipped (relaunch after a
# crash); a failing run is logged and the batch goes on. At the end:
# series_pca.py --stage compare -> comparison.csv, decision.json, rmse_vs_h.png.
# -BigDir D:\Wind_BWU_big puts each run's big/ arrays (~0.6 GB) on another drive: the
# first launch (2026-11-26) filled C: and the last 4 runs failed while saving.

param([string]$Python = "python", [string]$BigDir = "")

$ErrorActionPreference = "Continue"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot   # Agent_Test/

$OUT_NAME = "pca_series_2026-11"
$OUT = Join-Path $PSScriptRoot "results\$OUT_NAME"
$LOG = Join-Path $OUT "run_gpu_pca.log"
$S = "results/$OUT_NAME"
$T_START = Get-Date
$FAILED = @()

# Keep Windows from sleeping while the batch runs (released when this window closes)
Add-Type -Name Power -Namespace Win32 -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
[void][Win32.Power]::SetThreadExecutionState(0x80000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

function Say([string]$msg, [string]$color = "Cyan") {
    $line = "[{0:yyyy-MM-dd HH:mm:ss}] {1}" -f (Get-Date), $msg
    Write-Host $line -ForegroundColor $color
    Add-Content -Path $LOG -Value $line -Encoding UTF8
}

function Train([string[]]$a) {
    $free = (Get-PSDrive (Split-Path $PSScriptRoot -Qualifier).TrimEnd(":")).Free / 1GB
    Say ("train_patchtst_v2.py " + ($a -join " ") + ("   [free on this drive: {0:N1} GB]" -f $free))
    $t0 = Get-Date
    & $Python -u patchtst/train_patchtst_v2.py @a
    if ($LASTEXITCODE -ne 0) {
        Say "  FAILED (exit code $LASTEXITCODE): see that run's train.log" "Red"
        $script:FAILED += ($a -join " ")
        return
    }
    Say ("  done in {0:N1} min" -f ((Get-Date) - $t0).TotalMinutes) "Green"
}

foreach ($f in @("static_pca_r3.csv", "static_pca_lbo.csv", "static_raw_r3.csv")) {
    if (-not (Test-Path (Join-Path $OUT $f))) {
        Write-Host "Missing $S/$f : run '$Python series_pca.py' first" -ForegroundColor Red
        exit 1
    }
}

$M = @("--scope", "all", "--seq", "2000", "--patch-len", "128", "--patch-stride", "64",
       "--demean", "--out-dir", $OUT_NAME)
if ($BigDir) { $M += @("--big-dir", $BigDir) }
$PCA = @("--static", "$S/static_pca_r3.csv")
Say "===== Experiment 8: PCA of the series as a static token (python: $Python) =====" "Yellow"
Train (@("--tag", "8a") + $PCA + $M)
Train (@("--tag", "8p", "--static-shuffle", "0") + $PCA + $M)
Train (@("--tag", "8r", "--static", "$S/static_raw_r3.csv") + $M)
Train (@("--tag", "8b", "--exclude-ratios", "1_1_4", "3_1_3", "--static", "$S/static_pca_lbo.csv") + $M)
foreach ($seed in @("43", "44")) {
    Train (@("--tag", "8a", "--seed", $seed) + $PCA + $M)
}
Say "----- plan runs done; extra: placebo seeds 43 / 44 -----" "Yellow"
foreach ($seed in @("43", "44")) {
    Train (@("--tag", "8p", "--static-shuffle", "0", "--seed", $seed) + $PCA + $M)
}

Say "series_pca.py --stage compare"
& $Python -u series_pca.py --stage compare
if ($LASTEXITCODE -ne 0) { Say "  compare FAILED (exit code $LASTEXITCODE)" "Red" }

[void][Win32.Power]::SetThreadExecutionState(0x80000000)   # ES_CONTINUOUS: may sleep again

if ($FAILED.Count -gt 0) { Say ("FAILED runs:`n  " + ($FAILED -join "`n  ")) "Red" }
Say ("ALL DONE in {0:N1} h. Results: $S/comparison.csv, decision.json, rmse_vs_h.png" -f `
     ((Get-Date) - $T_START).TotalHours) "Green"
