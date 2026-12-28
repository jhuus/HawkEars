"""Exercise the frozen inference path with a tiny synthetic checkpoint."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from britekit.core.birdcode import BirdCodePredictor
from hawkears.gui.services.model_coverage import birdcode_runtime_error
from sound_event_detection.models.frame_detector import create_detector_from_config


def check_birdcode():
    labels = ["a", "b"]
    config = {
        "encoder": {"type": "audioprotopnet_frame", "num_prototypes": 4},
        "labels": labels,
    }
    backbone = {
        "model_type": "convnext",
        "hidden_act": "gelu",
        "patch_size": 4,
        "hidden_sizes": [4, 4, 4, 4],
        "depths": [1, 1, 1, 1],
        "layer_norm_eps": 1e-12,
    }
    with TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "labels.txt").write_text("a\nb\n", encoding="utf-8")
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        path = root / "convnext-config.json"
        path.write_text(json.dumps(backbone), encoding="utf-8")
        model = create_detector_from_config(
            config, labels=labels, backbone_config_path=path
        )
        torch.nn.init.ones_(model.encoder.prototype_vectors)
        torch.save(model.state_dict(), checkpoint / "best_model.pt")
        scores = []
        for scope, selection in (("global", None), ("canada", ["b"])):
            error = birdcode_runtime_error(scope)
            if error:
                raise RuntimeError(error)
            predictor = BirdCodePredictor(
                root,
                ["b"],
                {"b": {"enabled": True, "labels": ["b"], "aggregation": "direct"}},
                output_labels=selection,
            )
            result = predictor.get_frame_map(
                "synthetic",
                decoded_audio=(np.zeros((1, 6 * 24000), dtype=np.float32), 24000),
            )
            if result.scores.shape != (24, 1) or not np.isfinite(result.scores).all():
                raise RuntimeError(f"Invalid BirdCODE predictions for {scope}")
            scores.append(result.scores)
            del predictor
        np.testing.assert_allclose(*scores, atol=1e-5)
