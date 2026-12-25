# One-time setup of a Windows training GPU machine (PowerShell). Python >= 3.11 required.
#   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_machine.ps1
#   $env:CUDA_TAG="cu126"; powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_machine.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$cuda = if ($env:CUDA_TAG) { $env:CUDA_TAG } else { "cu128" }
$commit = "6f3f51f4d667f5c3eef89484d151ffd39d2c2b89"

if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".venv\Scripts\python.exe"
& $py -m pip install -q --upgrade pip
& $py -m pip install -q torch==2.11.0 torchaudio==2.11.0 --index-url "https://download.pytorch.org/whl/$cuda"
& $py -m pip install -q -r requirements-research.txt
& $py -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.__version__, torch.cuda.get_device_name(0))"

if (-not (Test-Path third_party\finetune-hf-vits)) { git clone -q https://github.com/ylacombe/finetune-hf-vits third_party\finetune-hf-vits }
git -C third_party\finetune-hf-vits checkout -q $commit

& $py src\research\data\download_openslr79.py
if (-not (Test-Path dataset\openslr79_16k\prepare_log.json)) { & $py src\research\data\prepare_openslr79.py --workers 6 }
& $py src\research\data\verify_data.py
if (-not (Test-Path dataset\hf_openslr79)) { & $py src\research\data\export_hf.py }

if (-not (Test-Path checkpoints\mms-tts-kan-train\model.safetensors)) {
  Push-Location third_party\finetune-hf-vits
  & "..\..\$py" convert_original_discriminator_checkpoint.py --language_code kan --pytorch_dump_folder_path ..\..\checkpoints\mms-tts-kan-train
  Pop-Location
}
& $py -m pytest tests -q -p no:warnings
Write-Host "done. Next: .venv\Scripts\python src\research\hkl\train_hkl.py src\research\configs\pilot_S1_<date>.json"
