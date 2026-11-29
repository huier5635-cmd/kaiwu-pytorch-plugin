"""Verify the MNIST pipeline's device settings before it allocates a model."""

from pathlib import Path
import runpy
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture
def pipeline_components():
    """Load the real pipeline builder, config, and classifier without the SDK."""
    pytest.importorskip("sklearn")
    pytest.importorskip("tqdm")
    example = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"
    model = ModuleType("model")
    model.Config = runpy.run_path(str(example / "model" / "config.py"))["Config"]
    trainer = ModuleType("trainer")
    trainer.Trainer = Mock(side_effect=AssertionError("No model should be trained"))
    helpers = ModuleType("utils.helpers")
    helpers.plot_training_curves = Mock()
    downstream = ModuleType("downstream")
    with patch.dict(sys.modules, {
        "model": model, "trainer": trainer, "utils.helpers": helpers, "downstream": downstream,
    }):
        downstream.MLPClassifier = runpy.run_path(
            str(example / "downstream" / "classifier.py")
        )["MLPClassifier"]
        get_full_pipeline = runpy.run_path(
            str(example / "downstream" / "pipeline.py")
        )["get_full_pipeline"]
    return model.Config, get_full_pipeline


@pytest.mark.parametrize(
    ("use_cuda", "available", "override", "expected"),
    [
        (False, True, None, "cpu"),
        (True, True, None, "cuda"),
        (True, False, None, "cpu"),
        (False, True, "cuda:1", "cuda:1"),
    ],
)
def test_classifier_respects_pipeline_device(
    pipeline_components, monkeypatch, tmp_path, use_cuda, available, override, expected
):
    """Use the pipeline flag by default and keep an explicit classifier device."""
    config_type, get_full_pipeline = pipeline_components
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    kwargs = {} if override is None else {"device": torch.device(override)}
    original_kwargs = kwargs.copy()
    config = config_type(
        use_cuda=use_cuda, classifier_kwargs=kwargs, output_dir=str(tmp_path)
    )
    classifier = get_full_pipeline(config).named_steps["classifier"]
    assert classifier.device == torch.device(expected)
    assert kwargs == original_kwargs
