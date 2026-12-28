"""Canadian fixed-window calibration, independent of family frame scaling."""

from functools import cache
import json

import numpy as np
from britekit.core.exceptions import InferenceError
from britekit.core.score_labeler import ScoreLabeler

from hawkears.core.model_modes import scale_scores
from hawkears.core.package_regions import default_package_region, package_resources


@cache
def _window_table():
    resource = package_resources(default_package_region()).joinpath(
        "data", "window-calibration.json"
    )
    return json.loads(resource.read_text(encoding="utf-8"))


def window_calibration(cfg, families, scope):
    """Select a fit only for the window, overlap and model count studied."""
    if scope != "canada" or cfg.infer.segment_len is None:
        return None
    table = _window_table()
    if cfg.infer.segment_len != table["window_seconds"]:
        return None
    if (
        "birdnet" in families
        and cfg.hawkears.birdnet_overlap_seconds != table["birdnet_overlap_seconds"]
    ):
        return None
    key = "+".join(
        code
        for family, code in (("hawkears", "HE"), ("birdnet", "BN"), ("birdcode", "BC"))
        if family in families
    )
    count = str(cfg.infer.max_models) if "hawkears" in families else "default"
    fit = table["parameters"][key].get(count)
    if fit is None:
        return None
    return fit["slope"], fit["intercept"], table["epsilon"]


class WindowScoreLabeler(ScoreLabeler):
    """Apply the fit after BriteKit pools each full or partial window."""

    def __init__(self, *args, window_platt, **kwargs):
        if window_platt is not None and not hasattr(ScoreLabeler, "_pool_windows"):
            raise InferenceError(
                "Window calibration requires BriteKit with 75/25 window pooling. "
                "Update BriteKit before generating four-second labels."
            )
        super().__init__(*args, **kwargs)
        self.window_platt = window_platt

    def _pool_windows(self, windows):
        pooled = super()._pool_windows(windows)
        if self.window_platt is None or self.window_platt[:2] == (1.0, 0.0):
            return pooled
        # Preserve masked classes and silence. A one-frame tail may alias the input.
        calibrated = scale_scores(
            pooled.astype(np.float64, copy=False), self.window_platt
        )
        return np.where(pooled > 0, calibrated, pooled)
