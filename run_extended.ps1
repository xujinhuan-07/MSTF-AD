
param(
    [string]$Python = 'D:\Anaconda3\envs\chengxu\python.exe',
    [ValidateSet('cpu', 'cuda')][string]$Device = 'cuda'
)

Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -B (Join-Path $PSScriptRoot 'extended_experiments.py') --device $Device
    if ($LASTEXITCODE -ne 0) { throw 'Supplementary training did not finish; see the error above.' }
    & $Python -B (Join-Path $PSScriptRoot 'analyze_extended.py')
    if ($LASTEXITCODE -ne 0) { throw 'Supplementary analysis failed; see the error above.' }
} finally {
    Pop-Location
}


"""	顺序调用补充实验和分析脚本的快捷入口"""