"""Local AudioProtoPNet inference for BriteKit's padded, half-overlapping windows.

Adapted from Earth Species Project sound-event-detection 0.1.0+hawkears.1.
Copyright (c) 2026 Earth Species Project. See the bundled BirdCODE-MIT.txt.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torchaudio import transforms

from .convnext import ConvNext


class MelTransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrogram = transforms.Spectrogram(n_fft=2048, hop_length=256)
        self.mel_scale = transforms.MelScale(n_mels=256, sample_rate=32000, n_stft=1025)
        self.amplitude_to_db = transforms.AmplitudeToDB(top_db=80)

    def forward(self, audio):
        mel = self.amplitude_to_db(self.mel_scale(self.spectrogram(audio)))
        return ((mel + 13.369) / 13.162).unsqueeze(1)


def _normalize(x, *, prototype):
    # BirdCODE appends two small channels before computing cosine similarity.
    eps = 1e-4
    x = torch.cat((x, x.new_full((x.size(0), 2, *x.shape[2:]), eps)), dim=1)
    length = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True) + eps)
    return x / (length + eps) if prototype else 64 * x / length


class FrameDetector(nn.Module):
    sample_rate = 32000
    window_duration = 5
    # 626 mel frames, 32x ConvNeXt stride, 2x bilinear upsampling.
    frame_rate = 38 / window_duration

    def __init__(self, backbone, labels, prototypes):
        super().__init__()
        self.labels = labels
        self.encoder = nn.Module()
        self.encoder.mel_transform = MelTransform()
        self.encoder.backbone = ConvNext(backbone)
        self.encoder.prototype_vectors = nn.Parameter(
            torch.empty(prototypes, backbone["hidden_sizes"][-1], 1, 1)
        )
        self.classifier = nn.Linear(prototypes // len(labels), len(labels))

    @classmethod
    def from_checkpoint_dir(cls, checkpoint_dir, config, *, backbone_config_path):
        directory = Path(checkpoint_dir)
        labels = (directory / "labels.txt").read_text(encoding="utf-8").splitlines()
        detector = create_detector_from_config(
            json.loads(Path(config).read_bytes()),
            labels=labels,
            backbone_config_path=backbone_config_path,
        )
        state = torch.load(
            directory / "best_model.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        detector.load_state_dict(state.get("model_state_dict", state))
        return detector.eval()

    def forward(self, audio):
        features = self.encoder.backbone(self.encoder.mel_transform(audio))
        features = nn.functional.interpolate(features, scale_factor=2, mode="bilinear")
        activations = nn.functional.conv2d(
            _normalize(features, prototype=False),
            _normalize(self.encoder.prototype_vectors, prototype=True),
        )
        pooled = torch.relu(activations / (64 * 1.01)).max(dim=2).values.transpose(1, 2)
        grouped = pooled.unflatten(-1, (len(self.labels), self.classifier.in_features))
        return (
            torch.einsum("...of,of->...o", grouped, self.classifier.weight.relu())
            + self.classifier.bias
        )

    @torch.no_grad()
    def run(self, audio, *, batch_size, device, overlap):
        window = self.sample_rate * self.window_duration
        hop = window // 2
        if (
            overlap != 0.5
            or audio.shape[0] != 1
            or audio.shape[1] < window
            or audio.shape[1] % hop
        ):
            raise ValueError(
                "Expected a single padded BirdCODE recording with half overlap"
            )
        windows = torch.from_numpy(audio[0]).unfold(0, window, hop)
        chunks = []
        for batch in windows.split(batch_size):
            scores = self(batch.to(device)).sigmoid().cpu().numpy()
            for frames in scores:
                # Split 19 overlapping frames into left and right margins of 9 and 10.
                start = 9 if chunks else 0
                end = None if len(chunks) == len(windows) - 1 else -10
                chunks.append(frames[start:end])
        return SimpleNamespace(
            predictions=np.concatenate(chunks)[None, :],
            class_names=self.labels,
            frame_rate=self.frame_rate,
        )


def create_detector_from_config(config, *, labels, backbone_config_path):
    encoder = config["encoder"]
    if (
        encoder["type"] != "audioprotopnet_frame"
        or not labels
        or encoder["num_prototypes"] % len(labels)
    ):
        raise ValueError("Unsupported BirdCODE detector configuration")
    backbone = json.loads(Path(backbone_config_path).read_bytes())
    return FrameDetector(backbone, labels, encoder["num_prototypes"])
