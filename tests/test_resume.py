"""Resuming must restore every weight, also with the memory layout LSTMs have on a GPU."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("utils.configuration_vits", reason="third_party/finetune-hf-vits missing")


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p_lstm = torch.nn.LSTM(8, 4, num_layers=2, bidirectional=True, batch_first=True)
        self.out = torch.nn.Linear(8, 1)

    def forward(self, x):
        return self.out(self.p_lstm(x)[0]).mean()


def pack_like_cudnn(lstm: torch.nn.LSTM) -> None:
    """Put all LSTM weights into one storage, as flatten_parameters() does on CUDA."""
    params = list(lstm.parameters())
    flat = torch.cat([p.detach().reshape(-1) for p in params])
    start = 0
    for p in params:
        p.data = flat[start: start + p.numel()].view_as(p)
        start += p.numel()


def test_training_state_round_trip_with_packed_lstm(tmp_path):
    from accelerate import Accelerator

    from research.hkl.train_hkl import save_training_state

    model = Net()
    model.p_lstm.cuda() if torch.cuda.is_available() else pack_like_cudnn(model.p_lstm)
    accelerator = Accelerator()
    model, opt = accelerator.prepare(model, torch.optim.AdamW(model.parameters(), 1e-2))
    x = torch.randn(2, 5, 8, device=accelerator.device)

    def step():
        opt.zero_grad(); accelerator.backward(model(x)); opt.step()

    step()
    want = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    save_training_state(accelerator, tmp_path / "checkpoint-1")
    step()
    after_two = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert any(not torch.equal(want[k], after_two[k]) for k in want)

    accelerator.load_state(str(tmp_path / "checkpoint-1"))
    for k, v in model.state_dict().items():
        assert torch.equal(v.cpu(), want[k]), k
    step()                                                     # optimizer state came back too
    for k, v in model.state_dict().items():
        assert torch.allclose(v.cpu(), after_two[k], atol=1e-6), k
