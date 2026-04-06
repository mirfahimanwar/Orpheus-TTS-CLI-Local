# setup.ps1 -- One-click Windows setup for Orpheus TTS
# Run from the OrpheuseTTS folder:
#   .\setup.ps1
#
# What it does:
#   1. Creates a Python virtual environment
#   2. Installs PyTorch with CUDA 12.8
#   3. Installs snac audio codec, transformers, accelerate, and extras
#   4. Installs sounddevice (--play) and librosa (--ref-audio voice cloning)
#
# Requirements:
#   - Python 3.10+
#   - NVIDIA GPU + CUDA 12.8 drivers (nvidia-smi should show CUDA 12.8)
#
# Models downloaded automatically on first use (~6 GB each):
#   canopylabs/orpheus-tts-0.1-finetune-prod  (default -- emotion tags, named voices)
#   canopylabs/orpheus-3b-0.1-pretrained      (auto-selected for --ref-audio voice cloning)
#
# Emotion tags (place inline at the point the emotion occurs):
#   <laugh>  <chuckle>  <sigh>  <cough>  <sniffle>
#   <groan>  <yawn>  <gasp>  <giggle>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ROOT = $PSScriptRoot

# ── 1. Create venv ────────────────────────────────────────────────────────────
if (Test-Path "$ROOT\venv\Scripts\python.exe") {
    Write-Host "[1/4] venv already exists -- skipping" -ForegroundColor Cyan
} else {
    Write-Host "[1/4] Creating virtual environment..." -ForegroundColor Cyan
    python -m venv "$ROOT\venv"
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}

$PIP    = "$ROOT\venv\Scripts\pip.exe"
$PYTHON = "$ROOT\venv\Scripts\python.exe"

# ── 2. Upgrade pip + install PyTorch with CUDA 12.8 ───────────────────────────
Write-Host "[2/4] Installing PyTorch (CUDA 12.8)..." -ForegroundColor Cyan
& $PYTHON -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

& $PIP install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }

# ── 3. Install orpheus-tts + snac codec ───────────────────────────────────────
# orpheus-tts (PyPI) wraps canopylabs/orpheus-tts-0.1-finetune-prod inference.
# snac provides the audio codec that decodes token sequences to waveforms.
# transformers + accelerate enable local inference without vllm.
# If `pip install orpheus-tts` fails (package not yet on PyPI), try:
#   pip install git+https://github.com/canopylabs/orpheus-tts
Write-Host "[3/4] Installing snac, transformers, and extras..." -ForegroundColor Cyan
& $PIP install snac huggingface-hub soundfile numpy transformers accelerate librosa
if ($LASTEXITCODE -ne 0) { throw "Core package install failed" }

# ── 4. Install extras ─────────────────────────────────────────────────────────
Write-Host "[4/4] Installing extras (sounddevice)..." -ForegroundColor Cyan
& $PIP install sounddevice
if ($LASTEXITCODE -ne 0) {
    Write-Host "  sounddevice install failed (--play won't work, but TTS will)" -ForegroundColor Yellow
}

# ── Done ──────────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host ""

# Activate the venv in the current shell (only works when dot-sourced: . .\setup.ps1)
. "$ROOT\venv\Scripts\Activate.ps1"
Write-Host "Venv activated." -ForegroundColor Green
Write-Host ""
Write-Host "Quick start:" -ForegroundColor Yellow
Write-Host '  python orpheus_tts.py "Hello there, nice to meet you."'
Write-Host '  python orpheus_tts.py "That is hilarious! <laugh> I cannot believe it." --play'
Write-Host '  python orpheus_tts.py --interactive'
Write-Host '  python orpheus_tts.py "I cannot do this anymore. <sigh> It hurts." --voice leah --play'
Write-Host '  python orpheus_tts.py "Say this in my voice." --ref-audio ref.wav --ref-text "verbatim transcript" --play'
Write-Host ""
Write-Host "Voices: tara (default), leah, jess, zoe  (female)" -ForegroundColor DarkGray
Write-Host "        leo, dan, mia, zac                 (male)"  -ForegroundColor DarkGray
Write-Host ""
Write-Host "Emotion tags (angle brackets, base form):" -ForegroundColor DarkGray
Write-Host "  <laugh>  <chuckle>  <sigh>  <cough>  <sniffle>" -ForegroundColor DarkGray
Write-Host "  <groan>  <yawn>  <gasp>  <giggle>" -ForegroundColor DarkGray
Write-Host ""
Write-Host "Note: First run downloads ~6 GB from HuggingFace (cached, only downloaded once)." -ForegroundColor DarkGray
Write-Host "      Voice cloning (--ref-audio) downloads a second ~6 GB pretrained model on first use." -ForegroundColor DarkGray
Write-Host "      If model is gated (403 error), run first:  hf auth login" -ForegroundColor DarkGray
Write-Host "      If you have connection issues, download manually:" -ForegroundColor DarkGray
Write-Host "        hf download canopylabs/orpheus-tts-0.1-finetune-prod --local-dir .\model" -ForegroundColor DarkGray
