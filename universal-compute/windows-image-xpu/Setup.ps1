[CmdletBinding()]
param([string]$Root = (Join-Path $env:LOCALAPPDATA 'CriderGPT\ImageXPU'))
$ErrorActionPreference = 'Stop'
function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed with exit code $LASTEXITCODE" }
}
if (-not (Test-Path -LiteralPath $Root)) {
    New-Item -ItemType Directory -Path $Root | Out-Null
}
$venv = Join-Path $Root '.venv-image-xpu'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    if (Test-Path -LiteralPath $venv) { throw 'An incomplete environment exists. Select a new installation root.' }
    Invoke-Checked 'py' @('-3.11', '-m', 'venv', $venv)
}
Invoke-Checked $python @('-m', 'pip', '--isolated', 'install', '--index-url', 'https://download.pytorch.org/whl/xpu', 'torch==2.9.1+xpu', 'torchvision==0.24.1+xpu')
Invoke-Checked $python @('-m', 'pip', '--isolated', 'install', '--index-url', 'https://pypi.org/simple', '-r', (Join-Path $PSScriptRoot 'requirements.txt'))
Invoke-Checked $python @('-m', 'pip', '--isolated', 'check')
$run = Join-Path $Root ('probe-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run | Out-Null
Invoke-Checked $python @((Join-Path $PSScriptRoot 'training_probe.py'), 'xpu', '--diffusion-only', '--checkpoint', (Join-Path $run 'probe.safetensors'))
Write-Output "Probe checkpoint directory: $run"
