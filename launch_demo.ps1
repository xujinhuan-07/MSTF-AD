param(
    [string]$Python = '',
    [ValidateRange(1024, 65535)][int]$Port = 8501,
    [switch]$Legacy
)

Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $Python) {
        $localVenv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
        if (Test-Path -LiteralPath $localVenv) { $Python = $localVenv }
        elseif (Test-Path -LiteralPath 'D:\Anaconda3\envs\chengxu\python.exe') { $Python = 'D:\Anaconda3\envs\chengxu\python.exe' }
        elseif (Get-Command python -ErrorAction SilentlyContinue) { $Python = (Get-Command python).Source }
        else { throw '未找到 Python。请安装依赖后使用 -Python 指定解释器。' }
    }
    & $Python -B (Join-Path $PSScriptRoot 'preflight.py')
    if ($LASTEXITCODE -ne 0) { throw '运行前检查未通过，请按上方提示补齐依赖或资源。' }
    if ($Legacy) {
        & $Python -m streamlit run (Join-Path $PSScriptRoot 'app.py') --server.address 127.0.0.1 --server.port $Port --server.headless true --browser.gatherUsageStats false
    } else {
        & $Python -B (Join-Path $PSScriptRoot 'server.py') --port $Port
    }
    $demoExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $demoExitCode
