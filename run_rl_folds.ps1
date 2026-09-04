# run_rl_folds.ps1 -- Sequentielles Walk-Forward-Retraining des RL-Daily-Agenten
# ==========================================================================
# Trainiert jeden Fold einzeln (python rl_agent.py --folds k --keep-all-seeds),
# damit der Regime-HMM pro Fold ohne Lookahead gefittet wird, und bewertet ihn
# direkt danach mit rl_honest_eval.py. Reihenfolge: informativste Folds zuerst
# (Baerenmarkt 2022, 2018, Flat 2015, Crash 2020), damit ein Abbruch am wenigsten
# kostet. Folds 7/8 (heute schon trainiert) zuletzt, diesmal mit Seed-Sicherung.
#
# Fold-Nummern (Anker 2016): -3 = Test 2015, 0 = Test 2018, 1 = 2019, 2 = 2020,
# 3 = 2021, 4 = 2022, 5 = 2023, 6 = 2024, 7 = 2025, 8 = 2026 YTD
#
# Aufruf:  powershell -File run_rl_folds.ps1            (alle Folds)
#          powershell -File run_rl_folds.ps1 -Folds 4,0  (Auswahl)
# Status:  logs/rl_full_retrain_status.txt, Log logs/rl_full_retrain_<datum>.log
param(
    [int[]]$Folds = @(4, 0, -3, 2, 1, 3, 5, 6, 7, 8),
    [string]$Start = "2011-01-01",
    [string]$End = "2026-09-02",
    [int]$Seeds = 5,
    [int]$Timesteps = 500000,
    [string]$Tickers = "AAPL NVDA AMD TSLA QQQ SPY"
)
$ErrorActionPreference = "Continue"
Set-Location "C:\Gamebreaking"
$stamp  = Get-Date -Format "yyyyMMdd"
$log    = "logs\rl_full_retrain_$stamp.log"
$status = "logs\rl_full_retrain_status.txt"

function Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $log -Value $line -Encoding utf8
    Write-Output $line
}

Log "START Folds=$($Folds -join ',') Seeds=$Seeds Steps=$Timesteps Start=$Start End=$End"
$done = @()
foreach ($k in $Folds) {
    "RUNNING fold $k (done: $($done -join ','))" | Out-File -FilePath $status -Encoding utf8
    Log "Fold ${k}: Training ..."
    $t0 = Get-Date
    $args1 = "rl_agent.py --folds $k --start $Start --end $End --n-timesteps $Timesteps --n-seeds $Seeds --keep-all-seeds --device cpu --tickers $Tickers"
    $p = Start-Process -FilePath "python" -ArgumentList $args1 -WorkingDirectory "C:\Gamebreaking" `
         -RedirectStandardOutput "logs\rl_train_fold${k}_$stamp.log" -RedirectStandardError "logs\rl_train_fold${k}_$stamp.err" `
         -WindowStyle Hidden -PassThru -Wait
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    Log "Fold ${k}: Training beendet, Exit=$($p.ExitCode), $mins min"
    if ($p.ExitCode -ne 0) {
        Log "Fold ${k}: FEHLER beim Training -> naechster Fold"
        continue
    }
    Log "Fold ${k}: Bewertung ..."
    $p2 = Start-Process -FilePath "python" -ArgumentList "rl_honest_eval.py --fold $k --n-boot 2000" -WorkingDirectory "C:\Gamebreaking" `
          -RedirectStandardOutput "logs\rl_eval_fold${k}_$stamp.log" -RedirectStandardError "logs\rl_eval_fold${k}_$stamp.err" `
          -WindowStyle Hidden -PassThru -Wait
    $verdict = Select-String -Path "logs\rl_eval_fold${k}_$stamp.log" -Pattern "VERDIKT" | Select-Object -Last 1
    Log "Fold ${k}: Eval Exit=$($p2.ExitCode)  $($verdict.Line.Trim())"
    $done += $k
}
"DONE folds: $($done -join ',')" | Out-File -FilePath $status -Encoding utf8
Log "ENDE (fertig: $($done -join ','))"
