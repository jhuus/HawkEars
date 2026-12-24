import logging
from types import SimpleNamespace

import numpy as np

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.frame_cache import FrameData
from hawkears.heuristics.canada.main import CanadaHeuristicsManager


def manager(*codes, mode="he", include=None, occurrence=None):
    cfg = HawkEarsBaseConfig()
    cfg.hawkears.model_mode = mode
    cfg.hawkears.low_band_classifier = False
    cfg.hawkears.exclude_list = None
    cfg.infer.min_score = 0.7
    cfg.train.sed_fps = 4
    rows = [(code, code, "", "") for code in codes]
    classes = ClassManager(cfg, include, apply_taxonomy=False, class_rows=rows)
    return CanadaHeuristicsManager(cfg, classes, occurrence, None)


def test_adjustments_preserve_evidence_and_trace_changed_ranges(caplog):
    mgr = manager("ANHU", "BAIS", "CCLO")
    raw = np.array([[0.81, 0.99, 0.76], [0, 0.99, 0.74]])
    raw.flags.writeable = False
    with caplog.at_level(logging.DEBUG, logger="hawkears.heuristics.canada.main"):
        result = mgr.adjusted_scores("test.wav", raw, 0)
    np.testing.assert_allclose(result, [[0.6075, 0.99, 0.57], [0, 0.99, 0.555]])
    assert "weak ANHU frames [0,1)" in caplog.text
    assert "weak CCLO frames [0,2)" in caplog.text
    cached = mgr.process_cached("test.wav", FrameData(raw, 0.5), 0)
    np.testing.assert_array_equal(result, cached)
    assert not np.shares_memory(raw, cached)


def test_boost_exemption_uses_embedded_code():
    mgr = manager("ANHU")
    mgr.class_mgr.class_info_by_index(0).code = "custom"
    rebuilt = CanadaHeuristicsManager(mgr.cfg, mgr.class_mgr, None, None)
    assert rebuilt.boost.class_indexes == []


def test_geographic_transfer_cannot_discard_selected_source():
    occ = SimpleNamespace(
        get_value=lambda path, name: {"HUGO": 0.0005, "MAGO": 0.3}[name]
    )
    mgr = manager("HUGO", "MAGO", include=["HUGO"], occurrence=occ)
    mgr.class_mgr.class_info_by_index(0).name = "Custom"
    raw = np.array([[0.91, 0.02]])
    np.testing.assert_array_equal(mgr.adjusted_scores("test.wav", raw, 0), raw)
