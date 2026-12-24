from types import SimpleNamespace

import numpy as np
import pytest

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.frame_cache import FrameData
from hawkears.heuristics.canada.community import load_tables, recording_month
from hawkears.heuristics.canada.main import CanadaHeuristicsManager


def manager(
    codes=("OVEN", "ANHU"), *, include=None, date=None, mode="he", context=None
):
    cfg = HawkEarsBaseConfig()
    cfg.hawkears.low_band_classifier = False
    cfg.hawkears.model_mode = mode
    cfg.hawkears.exclude_list = None
    cfg.infer.min_score = 0.7
    cfg.train.sed_fps = 4
    classes = ClassManager(
        cfg, include, apply_taxonomy=False, class_rows=[(c, c, "", "") for c in codes]
    )
    occ = SimpleNamespace(context=lambda p: context) if context is not None else None
    return CanadaHeuristicsManager(cfg, classes, occ, None, recording_date=date)


def clip():
    x = np.zeros((88, 2), np.float32)
    x[[1, 13], 0] = 0.95
    x[37:42, 1] = 0.8
    return x


def test_tables_use_embedded_codes_and_are_shared():
    table = load_tables()
    assert table is load_tables()
    assert len(table.codes) == 383
    assert not table.contrast.flags.writeable
    i, j = map(table.codes.index, ("OVEN", "ANHU"))
    assert table.contrast[0, i, j] == -3
    assert table.contrast[1, i, j] > -1.5
    assert np.all(table.contrast.diagonal(axis1=1, axis2=2) == 0)
    assert not np.any(table.contrast[~table.supported])


def test_excluded_companion_and_cached_evidence():
    mgr = manager(include=["ANHU"])
    raw = clip()
    raw.flags.writeable = False
    expected = raw.copy()
    expected[:, 1] *= 0.75
    for result in (
        mgr.adjusted_scores("file.wav", raw, 0),
        mgr.process_cached("file.wav", FrameData(raw, 22), 0),
    ):
        np.testing.assert_array_equal(result, expected)
    assert not raw.flags.writeable


@pytest.mark.parametrize(
    "value,path,expected",
    [
        ("20240630", "x", 6),
        ("0201", "x", 2),
        ("file", "x_2023-12-25.wav", 12),
        (None, "x_2023_01_02.wav", 1),
        ("2023-02-29", "x", 0),
        ("file", "undated", 0),
    ],
)
def test_month(value, path, expected):
    assert recording_month(value, path) == expected


def test_season_and_local_occurrence_protect_candidates():
    raw = clip()
    for mgr in (
        manager(date="0101"),
        manager(context=(True, 20)),
        manager(context=(False, 0)),
        manager(mode="he+bn"),
    ):
        np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
    assert manager(context=(False, 21)).adjusted_scores("test", raw, 0)[37, 1] < 0.7
    assert manager().adjusted_scores("test_20240101.wav", raw, 0)[37, 1] > 0.7


def test_independent_support_and_raw_and_adjusted_guards():
    mgr = manager()
    raw = clip()
    raw[13, 0] = 0
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
    raw = clip()
    raw[[1, 13], 1] = 0.51
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
    raw = clip()
    raw[37, 1] = 0.85
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
    raw = clip()
    coverage = np.ones_like(raw, dtype=bool)
    coverage[1, 1] = False
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0, coverage), raw)
    assert mgr.community.observe("test", raw[:0], None) is None
    raw[37, 1] = 0.95
    evidence = mgr.community.observe("test", raw, None)
    post = clip()
    mgr.community.apply("test", post, evidence)
    np.testing.assert_array_equal(post, clip())


def test_partial_minutes_and_boundary_spanning_events():
    mgr = manager()
    raw = np.zeros((310, 2))
    raw[[1, 13, 244, 256], 0] = 0.95
    raw[238:242, 1] = 0.79
    np.testing.assert_array_equal(mgr.adjusted_scores("x", raw, 0), raw)
    raw[238:242, 1] = 0
    raw[290:294, 1] = 0.79
    assert mgr.adjusted_scores("x", raw, 0)[290, 1] < 0.7
    raw[240:, 0] = 0
    np.testing.assert_array_equal(mgr.adjusted_scores("x", raw, 0), raw)
