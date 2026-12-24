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


@pytest.mark.parametrize(
    "gap,protected", [(7, False), (8, True), (120, True), (121, False)]
)
def test_repeated_thrush_phrases_stand_out_over_peepers(gap, protected):
    mgr = manager("SWTH", "FROG-PEEP", include=["SWTH"])
    raw = np.tile([0.0, 0.8], (170, 1))
    raw[:2] = raw[gap : gap + 2] = [0.70, 0.49]
    # A single clear frame and a phrase overlapping peepers remain suppressed.
    raw[145] = [0.85, 0.1]
    raw[155:158] = [0.9, 0.50]
    result = mgr.adjusted_scores("test", raw, 0)
    expected = raw.copy()
    expected[145:, 0] = 0
    if not protected:
        expected[:, 0] = 0
    np.testing.assert_array_equal(result, expected)


def test_hawk_needs_sustained_support_and_continuous_time_clear_of_sparrow():
    mgr = manager("BWHA", "WTSP")
    raw = np.zeros((40, 2))
    # The first hawk call briefly dips below 0.50. WTSP overlaps its start
    # and the radius would otherwise suppress even the end of the call.
    raw[:8, 0] = [0.61, 0.71, 0.70, 0.56, 0.45, 0.69, 0.67, 0.55]
    raw[:4, 1] = 0.6
    raw[15:22, 0] = 0.8  # Under two seconds.
    raw[15:18, 1] = 0.6
    raw[30:38, 0] = 0.8  # Four quiet frames, but split into two pairs.
    raw[[30, 31, 34, 35], 1] = 0.6
    expected = raw.copy()
    expected[15:, 0] = 0
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), expected)


@pytest.mark.parametrize("mode", HE_MODES + EXTERNAL_MODES)
def test_marsh_discounts_use_unselected_competitors_and_preserve_cache(mode):
    mgr = manager(
        "VIRA", "RWBL", "AMBI", "FROG-PEEP", include=["VIRA", "AMBI"], mode=mode
    )
    raw = np.zeros((40, 4), dtype=np.float32)
    raw[3:8, 0] = [0.5, 0.6, 0.7, 0.6, 0.5]
    raw[4, 1] = 0.75
    raw[8, 2] = 0.8
    raw[20, 3] = 0.7  # Exactly three seconds later.
    raw[30] = [0.9, 0.9, 0.9, 0.9]
    raw.flags.writeable = False
    expected = raw.copy()
    if mode in HE_MODES:
        expected[3:8, 0] *= 0.75
        expected[8, 2] *= 0.70
    np.testing.assert_allclose(mgr.adjusted_scores("test", raw, 0), expected)
    np.testing.assert_allclose(
        mgr.process_cached("test", FrameData(raw, 10), 0), expected
    )


def test_rail_spares_clipped_calls_and_requires_blackbird_during_the_run():
    mgr = manager("VIRA", "RWBL")
    raw = np.zeros((32, 2))
    raw[[0, 31]] = [0.8, 0.95]
    raw[4] = [0.759, 0.701]  # Peterson Pink-1, insufficient blackbird support.
    raw[8] = [0.718, 0.931]  # Peterson Pink-2.
    raw[12, 0] = 0.8
    raw[13, 1] = 0.95
    raw[16:22] = [0.8, 0.8]
    raw[25] = [0.69, 0.85]
    expected = raw.copy()
    expected[8, 0] *= 0.75
    np.testing.assert_allclose(mgr.adjusted_scores("test", raw, 0), expected)


def test_bittern_discount_requires_nearby_peepers_and_a_short_moderate_call():
    mgr = manager("AMBI", "FROG-PEEP")
    raw = np.zeros((60, 2))
    raw[0, 0] = raw[25, 0] = 0.80
    raw[12, 1] = 0.70  # In range of the first call only.
    raw[40:46] = [0.8, 0.9]
    raw[59] = [0.8, 0.69]
    expected = raw.copy()
    expected[0, 0] *= 0.70
    np.testing.assert_allclose(mgr.adjusted_scores("test", raw, 0), expected)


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


@pytest.mark.parametrize("mode", [*HE_MODES, "birdnet+hawkears"])
def test_boost_floor_only_increases_for_hawkears_birdnet_pair(mode):
    mgr = manager("AMRO", mode=mode)
    mgr.cfg.infer.min_score = 0.5
    raw = np.full((28, 1), 0.9, dtype=np.float32)
    raw[24:, 0] = [0.35, 0.38, 0.40, 0.41]
    expected = raw.copy()
    start = 27 if mode in ("he+bn", "birdnet+hawkears") else 25
    expected[:24] **= 0.4
    expected[start:] **= 0.4
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), expected)
    np.testing.assert_array_equal(
        mgr.process_cached("test", FrameData(raw, 7), 0), expected
    )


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


@pytest.mark.parametrize("mode", HE_MODES)
def test_dove_confusion_is_local_and_cache_safe(mode):
    mgr = manager("FLOW", "MODO", mode=mode)
    raw = np.zeros((80, 2), dtype=np.float32)
    raw[[0, 20, 40], 1] = 0.80
    raw[45:48, 0] = [0.0754, 0.983, 0.0754]
    raw[51, 1] = 0.0074  # One second after the last supported frame.
    raw[56, 0] = 0.91  # Beyond the radius.
    raw[65:68, 0] = [0.5, 0.9927, 0.85]
    raw[65, 1] = 0.81
    raw[79, 0] = 0.83
    raw[75, 1] = 0.2
    expected = raw.copy()
    expected[45:48, 0] = expected[79, 0] = 0
    raw.flags.writeable = False
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), expected)
    cached = mgr.process_cached("test", FrameData(raw, 20), 0)
    np.testing.assert_array_equal(cached, expected)


@pytest.mark.parametrize(
    "last,dove,owl,local,suppress",
    [
        (39, 0.8, 0, 0.33, False),
        (40, 0.6668, 0, 0.33, False),
        (40, 0.6669, 0.1089, 0.33, False),
        (40, 0.6669, 0, 0.0073, False),
        (40, 0.6669, 0.1088, 0.0074, True),
    ],
)
def test_flow_requires_spaced_dove_evidence(last, dove, owl, local, suppress):
    mgr = manager("FLOW", "MODO", include=["FLOW"])
    raw = np.zeros((60, 2))
    raw[0:3, 1] = raw[20, 1] = 0.85
    raw[last] = [owl, dove]
    raw[55] = [0.95, local]
    result = mgr.adjusted_scores("test", raw, 0)
    assert result[55, 0] == (0 if suppress else 0.95)
    np.testing.assert_array_equal(result[:, 1], raw[:, 1])


@pytest.mark.parametrize("mode", EXTERNAL_MODES)
def test_dove_rule_skips_external_only_modes(mode):
    mgr = manager("FLOW", "MODO", mode=mode)
    raw = np.zeros((60, 2))
    raw[[0, 20, 40], 1] = 0.9
    raw[55] = [0.95, 0.33]
    np.testing.assert_array_equal(mgr.adjusted_scores("test", raw, 0), raw)
