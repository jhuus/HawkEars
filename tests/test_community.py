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


@pytest.mark.parametrize("mode", ["he", "he+bc", "he+bn", "he+bc+bn"])
def test_excluded_companion_and_cached_evidence(mode):
    mgr = manager(include=["ANHU"], mode=mode)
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
        manager(mode="bn"),
        manager(mode="bc"),
        manager(mode="bc+bn"),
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


SAPS = ("EABL", "INBU", "YBSA", "RNSA", "RBSA", "WISA", "WETA")


def sapsuckers():
    raw = np.zeros((100, len(SAPS)), dtype=np.float32)
    raw[[0, 12], 0] = 0.95
    raw[[24, 36], 1] = 0.94
    raw[56:60, 2:5] = [0.96, 0.94, 0.93]
    return raw


@pytest.mark.parametrize("mode", ["he", "he+bc", "he+bn", "he+bc+bn"])
def test_sapsucker_duplicate_and_separate_call(mode):
    mgr = manager(SAPS, date="0601", mode=mode)
    raw = sapsuckers()
    raw[90:92, 3] = 0.99
    raw.flags.writeable = False
    expected = raw.copy()
    expected[56:60, 3:5] = 0
    np.testing.assert_array_equal(mgr.adjusted_scores("x", raw, 0), expected)
    np.testing.assert_array_equal(
        mgr.process_cached("x", FrameData(raw, 25), 0), expected
    )
    assert raw[56, 3] > 0.9


@pytest.mark.parametrize("case", ["one", "dependent", "contrary", "excluded", "region"])
def test_unresolved_sapsuckers(case):
    raw = sapsuckers()
    if case == "one":
        raw[36, 1] = 0.89
    if case == "dependent":
        raw[[24, 36], 5] = 0.6
    if case == "contrary":
        raw[[0, 12], 6] = 0.98
    mgr = manager(
        SAPS,
        include=["RNSA", "RBSA"] if case == "excluded" else None,
        context=(True, 22) if case == "region" else None,
    )
    np.testing.assert_array_equal(mgr.adjusted_scores("x", raw, 0), raw)


def test_overlap_and_score_guards():
    mgr = manager(SAPS)
    raw = sapsuckers()
    raw[56, 2] = 0.4
    raw[56, 4] = 0.86
    result = mgr.adjusted_scores("x", raw, 0)
    assert not result[56:60, 4].any()
    np.testing.assert_array_equal(result[:, 3], raw[:, 3])
    raw[57, 2] = 0.4
    np.testing.assert_array_equal(mgr.adjusted_scores("x", raw, 0), raw)
    raw[56:60, 2] = 0.75
    np.testing.assert_array_equal(mgr.adjusted_scores("x", raw, 0), raw)
    raw[56:60, 2] = 0.88
    mgr.cfg.infer.min_score = 0.9
    np.testing.assert_array_equal(mgr.adjusted_scores("x", raw, 0), raw)


def test_review_alternative_never_promotes_a_score(caplog):
    mgr = manager(SAPS)
    raw = sapsuckers()
    raw[56:60, 2:5] = [0.68, 0.74, 0]
    with caplog.at_level("DEBUG"):
        result = mgr.adjusted_scores("x", raw, 0)
    assert "review only RNSA" in caplog.text
    np.testing.assert_array_equal(result[:, 2], raw[:, 2])
    assert (result <= raw).all()


def test_cached_low_band_evidence_precedes_community_decisions():
    mgr = manager(("RUGR", "ANHU"))
    raw = clip()
    low = raw[:, :1].copy()
    raw[:, 0] = 0
    mgr.low_band.enabled = True
    mgr.low_band.cache_indexes = [0]
    mgr.low_band.class_indexes = [(0, 0, 0.8)]
    result = mgr.process_cached("x", FrameData(raw, 22, low_band=low), 0)
    merged = clip()
    mgr.process_remaining("x", merged, 0, None)
    np.testing.assert_array_equal(result, merged)
    assert result[37, 1] < 0.7
    assert not raw[:, 0].any()
    np.testing.assert_array_equal(low, clip()[:, :1])
