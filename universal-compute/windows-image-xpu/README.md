# CriderGPT Image XPU pilot for Windows

Run from an extracted copy on the Windows PC with Python 3.11 x64 and its existing Intel driver. The setup uses the official Windows XPU wheels for PyTorch 2.9.1 and torchvision 0.24.1. It creates an independent environment in `%LOCALAPPDATA%\CriderGPT\ImageXPU\.venv-image-xpu`. It does not change the DirectML worker or set up a Windows service.

```powershell
.\Setup.ps1
$root = Join-Path $env:LOCALAPPDATA 'CriderGPT\ImageXPU'
$python = Join-Path $root '.venv-image-xpu\Scripts\python.exe'
$cache = Join-Path $root 'sd15'
& $python .\model_cache.py $cache --download
& $python .\image_trial.py render $cache (Join-Path $root 'render-384') --size 384 --prompt 'A red tractor beside a white barn in natural daylight.'
```

The cache contains public Stable Diffusion 1.5 files pinned to revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`. Windows curl resumes incomplete downloads. Files publish under their final names only after checking size and SHA-256 against the PVE cache manifest. Setup and probes require an interactive Windows execution path. If XPU or the profiler fails, preserve the error and report this as an unverified GPU.

For optional adapter comparison, supply `--adapter` and `--adapter-sha256` with an exact verified local adapter. The six-step portrait/gear checkpoint has SHA-256 `e78be292d997f62e5020119c54b13f2f525b864358a6fcd2de4a74b6583d1a09`. Its starting adapter has SHA-256 `a01164d0f891dff32f04c75f966603ffb176b288f02b75cb4d520064eb17922b`. Both are 148,624 bytes.

For training, supply a reviewed JSON manifest next to 2–32 JPEG, PNG, or WebP images. Each record requires `name`, `size`, `sha256`, `caption`, and `training_authorized: true`. Pass the independent manifest SHA-256. Use a fresh output directory for each run.

```powershell
& $python .\image_trial.py train $cache (Join-Path $root 'trial-384') --size 384 --steps 4 --dataset reviewed.json --dataset-sha256 $approvedManifestHash
```

After verified 384 execution, use identical data, prompt, configuration, and seeds with separate 512 CPU and XPU jobs. The portable control uses FP32 on CPU and FP16 frozen model weights with FP32 LoRA parameters on XPU. Report this precision difference. The progress file records measured losses, step durations, allocated VRAM when available, and estimated time. Kernel evidence is collected for the synthetic XPU probe. Device-placement checks in the local trial do not substitute for full operation-level profiling.

`approved_fetch.py` supports resumable private SFTP downloads from the existing server account with strict host-key checking and required artifact size and SHA-256. It requires explicit approval for each exact artifact and an existing readable destination path on the server outside the smoke queue. No private media, adapter weights or credentials are included in this package. Automatic job dispatch, checkpoint return, live Training Studio telemetry and a real XPU training run remain pending.
