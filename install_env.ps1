param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('cpu', 'cuda')]
    [string] $Device
)

$ErrorActionPreference = 'Stop'

function Invoke-Checked([string] $Executable, [string[]] $Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$([IO.Path]::GetFileName($Executable)) failed (exit code $LASTEXITCODE). See the output above."
    }
}

function Get-Tool([string] $Name, [string] $PackageId) {
    $tool = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($tool) { return $tool.Source }

    $winget = Get-Command 'winget.exe' -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $winget) { throw "$Name was not found. Install $PackageId or enable Windows Package Manager, then retry." }

    Write-Host "Installing $Name with Windows Package Manager..."
    Invoke-Checked $winget.Source @('install', '--id', $PackageId, '--exact', '--source', 'winget',
        '--scope', 'user', '--accept-package-agreements', '--accept-source-agreements', '--disable-interactivity') |
        Out-Host
    $env:Path = "$env:Path;$([Environment]::GetEnvironmentVariable('Path', 'Machine'));" +
        "$([Environment]::GetEnvironmentVariable('Path', 'User'));$env:LOCALAPPDATA\Microsoft\WinGet\Links"
    $tool = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $tool) { throw "$Name was installed but is not visible on PATH. Open a new terminal and rerun setup." }
    return $tool.Source
}

Push-Location -LiteralPath $PSScriptRoot
try {
    if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'This installer requires an x64 Windows PowerShell process.'
    }
    if ($Device -eq 'cuda') {
        $smi = Get-Command 'nvidia-smi.exe' -CommandType Application -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $smi) { throw 'NVIDIA driver not detected. Install a current NVIDIA driver supporting CUDA 12.8, or run install_cpu.cmd.' }
        Invoke-Checked $smi.Source @('--query-gpu=name,driver_version', '--format=csv,noheader')
    }

    Write-Host '[1/4] Checking uv and FFmpeg...'
    $uv = Get-Tool 'uv.exe' 'astral-sh.uv'
    $ffmpeg = Get-Tool 'ffmpeg.exe' 'Gyan.FFmpeg'
    Invoke-Checked $ffmpeg @('-version')

    Write-Host '[2/4] Preparing isolated Python 3.11 environment...'
    $environment = Join-Path $PSScriptRoot ".venv-$Device"
    $python = Join-Path $environment 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if (Test-Path -LiteralPath $environment) {
            throw "An incomplete environment already exists at $environment. Rename it before retrying."
        }
        Invoke-Checked $uv @('venv', '--python', '3.11', $environment)
    }
    Write-Host 'Checking that the environment uses x64 Python 3.11...'
    Invoke-Checked $python @('-c', 'import sys; raise SystemExit(int(not (sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32)))')

    Write-Host "[3/4] Installing the WebUI and $Device dependencies (first install may take several minutes)..."
    $channel = if ($Device -eq 'cuda') { 'cu128' } else { 'cpu' }
    $wheelRoot = "https://download.pytorch.org/whl/$channel"
    $torchWheel = "torch @ $wheelRoot/torch-2.8.0%2B$channel-cp311-cp311-win_amd64.whl"
    $audioWheel = "torchaudio @ $wheelRoot/torchaudio-2.8.0%2B$channel-cp311-cp311-win_amd64.whl"
    Invoke-Checked $uv @('pip', 'install', '--python', $python, '-r', 'requirements-web.txt',
        $torchWheel, $audioWheel, 'torchcodec==0.7.0', 'ctranslate2==4.9.5')
    Invoke-Checked $uv @('pip', 'check', '--python', $python)

    Write-Host '[4/4] Testing imports and the selected device...'
    @'
import sys
import faster_whisper
import gradio
from pyannote.audio import Pipeline
import torch
import torchaudio
from voiceprep import check_compute_device

device = sys.argv[1]
if device == 'cpu' and torch.version.cuda is not None:
    raise SystemExit('Expected a CPU-only PyTorch wheel.')
try:
    check_compute_device(device)
    print(f'PyTorch {torch.__version__} / torchaudio {torchaudio.__version__}: {torch.zeros(1, device=device).device}')
except (OSError, RuntimeError) as exc:
    raise SystemExit(str(exc)) from None
'@ | & $python -X utf8 - $Device
    if ($LASTEXITCODE -ne 0) { throw 'Device or import check failed. Setup is not complete.' }

    $cache = Join-Path $PSScriptRoot 'models\hf-cache'
    New-Item -ItemType Directory -Path $cache -Force | Out-Null
    Write-Host "Setup complete. Start the WebUI from the project directory with:"
    Write-Host ('$env:HF_HUB_CACHE = (Resolve-Path ''.\models\hf-cache'').Path')
    Write-Host ".\.venv-$Device\Scripts\python.exe webui.py --device $Device"
    Write-Host 'Hugging Face login and model downloads are not performed by setup.'
    exit 0
} catch {
    Write-Host "Setup failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Pop-Location
}
