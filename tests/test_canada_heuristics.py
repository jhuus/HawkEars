import logging
from types import SimpleNamespace

import numpy as np
import pytest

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
    if occurrence is not None:
        occurrence.context = lambda _: (True, None)
    return CanadaHeuristicsManager(cfg, classes, occurrence, None)


HE_MODES = ("he", "he+bc", "he+bn", "he+bn+bc", "combined")
EXTERNAL_MODES = ("bc", "bn", "bc+bn")


@pytest.mark.parametrize("mode", HE_MODES)
def test_adjustments_preserve_evidence_and_trace_changed_ranges(caplog, mode):
    mgr = manager("ANHU", "BAIS", "CCLO", mode=mode)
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


@pytest.mark.parametrize("mode", HE_MODES)
def test_wtsp_preserves_harris_sparrow_and_unrelated_hawk_calls(mode):
    mgr = manager("HASP", "BWHA", "WTSP", include=["HASP", "BWHA"], mode=mode)
    raw = np.zeros((30, 3))
    raw[:4] = [0.78, 0.82, 0.56]
    raw[-1, 1] = 0.77
    result = mgr.adjusted_scores("test", raw, 0)
    np.testing.assert_array_equal(result[:, 0], raw[:, 0])
    assert not result[:4, 1].any()
    assert result[-1, 1] == 0.77
    raw[0, 1] = 0.90
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)


def test_varied_thrush_requires_strong_local_wtsp_evidence():
    mgr = manager("VATH", "WTSP")
    raw = np.zeros((60, 2))
    raw[0] = [0.78, 0.89]
    raw[24] = [0.78, 0.91]
    raw[49] = [0.88, 0.91]
    result = mgr.adjusted_scores("test", raw, 0)
    np.testing.assert_array_equal(result[[0, 24, 49], 0], [0.78, 0, 0.88])


def test_peepers_require_five_seconds_of_local_evidence():
    mgr = manager("SWTH", "FROG-PEEP")
    raw = np.zeros((100, 2))
    raw[[0, 90], 0] = 0.8
    raw[:19, 1] = 0.7
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
    raw[19, 1] = 0.7
    np.testing.assert_array_equal(
        mgr.adjusted_scores("test", raw, 0)[[0, 90], 0], [0, 0.8]
    )


def test_external_modes_bypass_hawkears_acoustic_rules():
    for mode in EXTERNAL_MODES:
        mgr = manager("WTSP", "HASP", "VATH", "BWHA", "SWTH", "FROG-PEEP", mode=mode)
        raw = np.tile([0.99, 0.8, 0.8, 0.8, 0.8, 0.8], (20, 1))
        np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)


def test_bairds_sparrow_spares_sustained_pipit_runs():
    mgr = manager("BAIS", "SPPI")
    raw = np.tile([0.97, 0.75], (8, 1))
    raw[3, 1] = 0
    result = mgr.adjusted_scores("test", raw, 0)
    np.testing.assert_array_equal(result[:3, 1], 0.75 * 0.75)
    np.testing.assert_array_equal(result[4:, 1], 0.75)


def test_boost_stays_within_fifteen_seconds_of_original_confirmation():
    mgr = manager("AMRO")
    raw = np.full((200, 1), 0.45, dtype=np.float32)
    raw[80:103] = 0.86
    raw[103] = 0.85
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
    raw[103] = 0.86
    raw[60] = 0.35
    expected = raw.copy()
    expected[20:164] **= 0.4
    expected[60] = 0.35
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), expected)


def test_boost_exceptions_and_biological_classes():
    mgr = manager(
        "Noise",
        "Speech",
        "Insects",
        "Other",
        "VATH",
        "WEFL",
        "SPGR",
        "Coyote",
        "FROG-BULL",
    )
    raw = np.full((25, 9), 0.9)
    raw[-1] = 0.45
    result = mgr.adjusted_scores("test", raw, 0)
    np.testing.assert_array_equal(
        result[-1] > 0.7, [False, False, False, False, True, False, False, True, True]
    )


def test_score_adjustments_require_hawkears():
    # Only AMRO reaches the confirmation count. The other two species
    # exercise the penalties without also qualifying for a boost.
    raw = np.zeros((30, 3))
    raw[:, 2] = 0.88
    raw[-1] = [0.75, 0.75, 0.45]
    for mode in EXTERNAL_MODES:
        mgr = manager("WEWA", "DUNL", "AMRO", mode=mode)
        np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
    for mode in HE_MODES:
        mgr = manager("WEWA", "DUNL", "AMRO", mode=mode)
        result = mgr.adjusted_scores("test", raw, 0)
        assert result[-1, 0] < result[-1, 1] < 0.75
        assert result[-1, 2] > 0.7
    mgr = manager("WEWA", "DUNL", "GBHE")
    raw = np.full((1, 3), 0.75)
    np.testing.assert_allclose(
        mgr.adjusted_scores("test", raw, 0),
        [[0.75 ** (1.5 + 0.25**3), 0.75 ** (1 + 0.25**3), 0.75]],
    )


def test_all_geographic_pairs_preserve_original_species_even_with_partial_coverage():
    from hawkears.heuristics.canada.rules import LOCATION_PAIRS

    pairs = [(src, dst) for src, others in LOCATION_PAIRS.items() for dst in others]
    assert len(pairs) == 44
    for src, dst in pairs:
        occ = SimpleNamespace(get_value=lambda _, name: 0.0 if name == src else 0.20)
        mgr = manager(src, dst, occurrence=occ)
        raw = np.array([[0.95, 0], [0.92, 0.25]])
        coverage = np.array([[True, False], [True, True]])
        # Some species have acoustic score penalties in either arm.
        acoustic = manager(src, dst).adjusted_scores("file", raw, 0, coverage)
        result = mgr.adjusted_scores("file", raw, 0, coverage)
        np.testing.assert_array_equal(result, acoustic)
        assert (result[:, 0] > 0.70).all()
        assert (result[:, 1] < 0.70).all()


def test_occurrence_and_rarities_preserve_acoustic_identity_and_selection():
    from hawkears.core.analyzer import Analyzer

    rates = {"BOOW": 0.00064, "WISN": 0.36, "RNSA": 0.0, "YBSA": 0.30, "RBSA": 0.0002}
    occ = SimpleNamespace(
        class_name_set=set(rates), get_value=lambda _, name: rates[name]
    )
    mgr = manager(
        *rates, "Rooster", "HUGO", include=[*rates, "Rooster"], occurrence=occ
    )
    mgr.class_mgr.class_info_by_code("RNSA").name = "Custom"
    a = Analyzer.__new__(Analyzer)
    a.check_occurrence = True
    a.class_mgr = mgr.class_mgr
    a.occur_mgr = occ
    a.cfg = mgr.cfg
    a.cfg.hawkears.save_rarities = True
    raw = np.array([[0.99, 0.59, 0.91, 0.1, 0.94, 0.88, 0.97]])
    scores = mgr.adjusted_scores("site", raw, 0)
    rare = a._update_frame_map(scores, "site")
    np.testing.assert_array_equal(scores, [[0.99, 0.59, 0, 0.1, 0.94, 0.88, 0]])
    np.testing.assert_array_equal(rare, [[0, 0, 0.91, 0, 0, 0, 0]])
    a.cfg.hawkears.save_rarities = False
    other = raw.copy()
    assert a._update_frame_map(other, "site") is None
    np.testing.assert_array_equal(scores, other)
