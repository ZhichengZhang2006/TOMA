$ErrorActionPreference='Continue'
Set-Location -LiteralPath $PSScriptRoot
$Host.UI.RawUI.WindowTitle='DUO-Task 完整模型训练'
$last=''
while ($true) {
    $lines=@('DUO-Task 完整模型训练', 'YOLO11n + TDMA + BFFR + CUDC', '训练输入 640，batch 4，有效 batch 8，计划 100 轮','')
    if (Test-Path 'reports/status.json') {
        try {
            $status=Get-Content 'reports/status.json' -Raw -Encoding UTF8 | ConvertFrom-Json
            $lines+=('状态 {0}    当前轮次 {1}/{2}' -f $status.stage,$status.epoch,$status.budget)
        } catch {}
    }
    if (Test-Path 'runs/full/results.csv') {
        $history=@(Import-Csv 'runs/full/results.csv')
        if ($history.Count) {
            $v=$history[-1]
            $lines+=('已完成 {0} 轮    验证 mAP50 {1}    mAP50-95 {2}' -f $v.epoch,$v.'metrics/mAP50(B)',$v.'metrics/mAP50-95(B)')
            if ($history.Count -ge 2) {
                $latest=@($history | Select-Object -Last 5)
                $seconds=([double]$latest[-1].time - [double]$latest[0].time)/($latest.Count-1)
                $remaining=[TimeSpan]::FromSeconds([Math]::Max(0,(100-[int]$v.epoch)*$seconds))
                $lines+=('最近约 {0:N1} 分钟/轮    估计余下 {1:N1} 小时' -f ($seconds/60),$remaining.TotalHours)
            }
        }
    }
    $lines+=''
    if (Test-Path 'reports/training_stdout.log') {
        $tail=Get-Content 'reports/training_stdout.log' -Tail 10 -Encoding UTF8
        $lines+=@($tail | Where-Object { $_ -notlike 'MODULE_DIAGNOSTICS*' } | ForEach-Object { $_ -replace '\x1B\[[0-?]*[ -/]*[@-~]','' })
    }
    if (Test-Path 'reports/training_stderr.log') {
        $lines+=@(Get-Content 'reports/training_stderr.log' -Tail 3 -Encoding UTF8 | ForEach-Object { $_ -replace '\x1B\[[0-?]*[ -/]*[@-~]','' })
    }
    $frame=$lines -join [Environment]::NewLine
    if ($frame -ne $last) {
        Clear-Host
        Write-Host $frame
        Write-Host ('更新于 {0:yyyy-MM-dd HH:mm:ss}' -f (Get-Date))
        $last=$frame
    }
    Start-Sleep -Seconds 3
}

