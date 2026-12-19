"""Compliance zones from the thresholds in src/config.py (zone 1 up to the first, zone 2 up to the second)."""

import pytest

from src.config import ExperimentConfig
from src.eu_compliance import classify_zone

CFG = ExperimentConfig()


def _condition(delta: float, burden: float, acc_drop: float) -> dict:
    return {
        "condition": 4,
        "n_cartridges": 4,
        "delta": delta,
        "oversight_burden": burden,
        "accuracy_drop": acc_drop,
    }


def test_thresholds_are_the_ones_in_the_paper() -> None:
    assert (CFG.zone1_delta_max, CFG.zone2_delta_max) == (0.05, 0.10)
    assert (CFG.zone1_burden_max, CFG.zone2_burden_max) == (0.20, 0.40)
    assert (CFG.zone1_acc_drop_max, CFG.zone2_acc_drop_max) == (0.05, 0.15)


def test_overall_zone_is_the_worst_article() -> None:
    # Drift exactly at the zone 1 limit stays compliant; burden 0.30 is caution; a 0.20 drop
    # is past the 0.15 limit, so the system is non-compliant overall.
    zone = classify_zone(_condition(delta=0.05, burden=0.30, acc_drop=0.20), CFG)
    assert zone["overall_zone"] == 3
    assert zone["overall_label"] == "Non-Compliant"
    assert {name: a["zone"] for name, a in zone["articles"].items()} == {
        "art_9": 1,
        "art_14": 2,
        "art_15": 3,
    }
    assert [step[:7] for step in zone["remediation"]] == ["Art. 14", "Art. 15"]


@pytest.mark.parametrize(
    ("delta", "expected"),
    [(0.05, 1), (0.0501, 2), (0.10, 2), (0.1001, 3)],
)
def test_zone_boundaries_belong_to_the_lower_zone(delta: float, expected: int) -> None:
    assert classify_zone(_condition(delta, 0.0, 0.0), CFG)["articles"]["art_9"]["zone"] == expected


def test_compliant_system_gets_no_remediation_steps() -> None:
    zone = classify_zone(_condition(delta=0.01, burden=0.10, acc_drop=0.0), CFG)
    assert zone["overall_label"] == "Compliant"
    assert zone["remediation"] == ["System operating within EU AI Act compliance bounds."]
