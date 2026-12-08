import numpy as np
import pandas as pd
import pytest

from claimguard import classifier, config, data


@pytest.fixture
def train_frame(make_row) -> pd.DataFrame:
    rows = []
    for i in range(200):
        major = i < 100
        fraud = (i % 10 < 7) if major else (i % 10 == 0)
        total = 30000 + 300 * i
        rows.append(
            make_row(
                claim_id=f"C{i:04d}",
                incident_severity="Major Damage" if major else "Minor Damage",
                total_claim_amount=total,
                injury_claim=0,
                property_claim=0,
                vehicle_claim=total,
                fraud_reported="Y" if fraud else "N",
            )
        )
    return pd.DataFrame(rows)


def test_features_use_only_four_claim_facts(make_row) -> None:
    frame = classifier.features([data.claim_facts(make_row())])
    assert list(frame.columns) == [
        "incident_severity",
        "incident_type",
        "authorities_contacted",
        "claim_to_premium",
    ]


def test_major_damage_scores_higher(train_frame) -> None:
    x, y = classifier.training_data(train_frame)
    model = classifier.new_model().fit(x, y)
    major, minor = classifier.model_scores(
        [
            data.claim_facts(train_frame.iloc[0]),
            data.claim_facts(train_frame.iloc[150]),
        ],
        model,
    )
    assert 0 <= minor < major <= 100
    assert major > 50 > minor


def test_out_of_fold_report(train_frame) -> None:
    x, y = classifier.training_data(train_frame)
    report = classifier.out_of_fold_report(x, y)
    assert report["auc"] > 0.7
    assert set(report) >= {"auc", "pr_auc", "brier", "ece", "auc_within_major_damage"}


def test_expected_calibration_error() -> None:
    y = np.array([0, 1, 0, 1])
    assert classifier.expected_calibration_error(y, np.array([0.0, 1.0, 0.0, 1.0])) == 0.0
    assert classifier.expected_calibration_error(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.0
    assert classifier.expected_calibration_error(y, np.array([0.9, 0.9, 0.9, 0.9])) == (
        pytest.approx(0.4)
    )


def test_saved_model_refuses_different_training_data(tmp_path, train_frame) -> None:
    train_path, model_path = tmp_path / "train.csv", tmp_path / "model.pkl"
    train_frame.to_csv(train_path, index=False, na_rep="?")
    classifier.fit(train_path, model_path)
    assert classifier.load(model_path, train_path) is not None

    train_frame.iloc[:150].to_csv(train_path, index=False, na_rep="?")
    classifier.load.cache_clear()
    with pytest.raises(RuntimeError, match="fitted on different data"):
        classifier.load(model_path, train_path)


def test_seed_is_used() -> None:
    assert classifier.new_model().named_steps["logistic"].random_state == config.SEED
