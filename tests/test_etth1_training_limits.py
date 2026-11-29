"""Regression tests for the ETTh1 training command's limits."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@pytest.mark.parametrize("flag", ["--epochs", "--max-train-batches"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_training_limits_stop_before_loading_data(
    flag: str,
    value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = (
        Path(__file__).parents[1] / "example/qdeq/simple/simple_train_example.py"
    )
    checkpoint = tmp_path / "model.pt"
    existing_checkpoint = b"an existing checkpoint"
    checkpoint.write_bytes(existing_checkpoint)

    def reject_setup(*_args: object) -> None:
        pytest.fail("An invalid training limit reached the trainer")

    # The CLI validation precedes any data loading or solver setup.
    # Keep this test independent of optional dependencies of the example.
    example = SimpleNamespace(
        DEFAULT_CHECKPOINT=checkpoint,
        DEFAULT_DATA_PATH=tmp_path / "ETTh1.csv",
        DEQForecaster=reject_setup,
        build_config=reject_setup,
        build_loaders=reject_setup,
        build_sampler=reject_setup,
        evaluate=reject_setup,
    )
    monkeypatch.setitem(sys.modules, "etth1_common", example)
    monkeypatch.setattr(sys, "argv", [str(script), flag, value])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")

    assert error.value.code == 2
    assert f"{flag} must be a positive integer" in capsys.readouterr().err
    assert checkpoint.read_bytes() == existing_checkpoint


@pytest.mark.parametrize(("max_batches", "expected_indices"), [(1, [0]), (5, [0, 1, 2])])
def test_training_limit_caps_loader_reads(
    max_batches: int,
    expected_indices: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Path(__file__).parents[1] / "example/qdeq/simple/simple_train_example.py"
    checkpoint = tmp_path / "model.pt"
    loaded = []

    class RecordingDataset(Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            loaded.append(index)
            return torch.zeros(1, 1), torch.ones(1, 1)

    class Forecaster(nn.Module):
        def __init__(self, *_args):
            super().__init__()
            self.offset = nn.Parameter(torch.tensor(0.0))
            self.deq = SimpleNamespace(
                get_last_stats=lambda: {"forward_nstep": 1, "backward_nstep": 1}
            )

        def forward(self, history):
            return history + self.offset

    example = SimpleNamespace(
        DEFAULT_CHECKPOINT=checkpoint,
        DEFAULT_DATA_PATH=tmp_path / "ETTh1.csv",
        DEQForecaster=Forecaster,
        build_config=lambda: None,
        build_loaders=lambda _path: {
            "train": DataLoader(RecordingDataset(), batch_size=1),
            "val": (),
            "test": (),
        },
        build_sampler=lambda *_args: None,
        evaluate=lambda *_args: {"mse": 0.0, "mae": 0.0, "steps": 1.0},
    )
    monkeypatch.setitem(sys.modules, "etth1_common", example)
    monkeypatch.setattr(
        sys, "argv", [str(script), "--epochs", "1", "--max-train-batches", str(max_batches)]
    )

    runpy.run_path(str(script), run_name="__main__")

    assert loaded == expected_indices
    assert checkpoint.is_file()
