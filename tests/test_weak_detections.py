from types import SimpleNamespace

import numpy as np
import pytest

from hawkears.heuristics.canada.weak_detections import WeakDetectionHeuristics


def make_rule(*codes, mode="he", excluded=()):
    entries = {
        code: SimpleNamespace(index=i, include=code not in excluded)
        for i, code in enumerate(codes)
    }
    return WeakDetectionHeuristics(
        SimpleNamespace(hawkears=SimpleNamespace(model_mode=mode)),
        SimpleNamespace(class_info_by_code=entries.get),
    )


def test_anhu_discounts_only_weak_singletons_including_at_edges():
    rule = make_rule("ANHU")
    scores = np.array([[0.70, 0, 0.85, 0, 0.71, 0.74, 0, 0.84]], dtype=np.float32).T
    expected = scores.copy()
    expected[[0, 7]] *= 0.75
    rule(scores)
    np.testing.assert_array_equal(scores, expected)


def test_unselected_source_can_explain_a_weak_event_but_not_a_separate_call():
    rule = make_rule("CCLO", "BAIS", excluded={"BAIS"})
    scores = np.array([[0.8, 0.95]] * 3 + [[0, 0], [0.8, 0]])
    expected = scores.copy()
    expected[:3, 0] *= 0.75
    rule(scores)
    np.testing.assert_array_equal(scores, expected)


@pytest.mark.parametrize("mode", ["bn", "birdcode", "he+bc", "he+bn"])
def test_other_models_unchanged(mode):
    rule = make_rule("BAIS", "CCLO", "ANHU", mode=mode)
    scores = np.array([[0.99, 0.72, 0.73]])
    rule(scores)
    np.testing.assert_array_equal(scores, [[0.99, 0.72, 0.73]])


@pytest.mark.parametrize(
    "rows",
    [
        [[0.89, 0.7]],  # weak source
        [[0.91, 0.88]],  # insufficient margin
        [[0.99, 0.71], [0.99, 0.71], [0, 0.71]],  # insufficient overlap
        [[0.99, 0.71], [0.99, 0.9]],  # strong target anywhere protects it
        [[0.75, 0.99]],  # reverse direction
    ],
)
def test_preserve_ambiguous_or_strong_detections(rows):
    scores = np.array(rows)
    make_rule("BAIS", "CCLO")(scores)
    np.testing.assert_array_equal(scores, rows)


def test_missing_excluded_and_confirmed_classes():
    rule = make_rule("ANHU", "BAIS", "CCLO", excluded={"CCLO"})
    scores = np.array([[0.75, 0.99, 0.8], [0, 0, 0], [0.90, 0, 0]])
    expected = scores.copy()
    rule(scores)
    make_rule("ANHU", excluded={"ANHU"})(scores[:1, :1])
    make_rule("CCLO")(scores[:, 2:])
    rule(scores[:0])
    np.testing.assert_array_equal(scores, expected)


def test_sustained_evidence_remains_eligible_for_boosting():
    scores = np.array([[0.99, 0.86]] * 24)
    expected = scores.copy()
    make_rule("BAIS", "CCLO")(scores)
    np.testing.assert_array_equal(scores, expected)


def test_multiple_explanations_apply_only_one_discount():
    scores = np.array([[0.99, 0.98, 0.80]])
    make_rule("BAIS", "NESP", "SAVS")(scores)
    np.testing.assert_allclose(scores, [[0.99, 0.98, 0.60]])
