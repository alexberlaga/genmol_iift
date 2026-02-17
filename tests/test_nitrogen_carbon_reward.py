import pytest

from scripts.exps.pmo.custom_rewards import (
    NitrogenCarbonRatioOracle,
    nitrogen_carbon_ratio,
    per_round_average,
)


def test_nitrogen_carbon_ratio_counts_atoms_correctly():
    assert nitrogen_carbon_ratio("NCCN") == 1.0
    assert nitrogen_carbon_ratio("CCN") == 0.5


def test_nitrogen_carbon_ratio_handles_invalid_or_non_carbon_molecules():
    assert nitrogen_carbon_ratio("") == 0.0
    assert nitrogen_carbon_ratio("not_a_smiles") == 0.0
    assert nitrogen_carbon_ratio("N#N") == 0.0


def test_nitrogen_carbon_oracle_has_expected_interface():
    oracle = NitrogenCarbonRatioOracle()
    assert oracle.name == "nitrogen_carbon_ratio"
    assert oracle("CCN") == 0.5
    assert oracle(["CCN", "NCCN"]) == [0.5, 1.0]


def test_per_round_average_reports_round_trend():
    scores = [0.2, 0.3, 0.4, 0.7, 0.8, 0.9]
    assert per_round_average(scores, round_size=3) == pytest.approx([0.3, 0.8])


def test_per_round_average_validates_round_size():
    with pytest.raises(ValueError, match="round_size must be > 0"):
        per_round_average([0.1], round_size=0)
