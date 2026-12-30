"""Settings of the web app."""
from dataclasses import dataclass


@dataclass
class HKLConfig:
    checkpoint_path: str = ""  # empty: use the model in the model/ folder (env HKL_CHECKPOINT overrides both)
    mms_model_name: str = "facebook/mms-tts-kan"  # served when there is no trained model
    use_cuda: bool = True
    cuda_device: int = 0
    sample_rate: int = 16000  # set from the loaded model
    normalize_before_inference: bool = True
    verbose: bool = True

    def get_device(self) -> str:
        import torch

        if self.use_cuda and torch.cuda.is_available():
            return f"cuda:{self.cuda_device}"
        return "cpu"
