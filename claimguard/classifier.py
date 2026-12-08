import argparse
import functools
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from claimguard import config, data
from claimguard.schemas import ClaimFacts

CATEGORIES = ["incident_severity", "incident_type", "authorities_contacted"]
NUMBERS = ["claim_to_premium"]


def features(facts: list[ClaimFacts]) -> pd.DataFrame:
    rows = [
        {**{c: getattr(f, c) for c in CATEGORIES}, "claim_to_premium": f.claim_to_premium}
        for f in facts
    ]
    return pd.DataFrame(rows, columns=CATEGORIES + NUMBERS)


def new_model() -> Pipeline:
    prepare = ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
            ("numbers", StandardScaler(), NUMBERS),
        ]
    )
    return Pipeline(
        [
            ("prepare", prepare),
            ("logistic", LogisticRegression(max_iter=5000, random_state=config.SEED)),
        ]
    )


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    which = np.minimum((p * bins).astype(int), bins - 1)
    gaps = [
        (which == b).mean() * abs(p[which == b].mean() - y[which == b].mean())
        for b in np.unique(which)
    ]
    return float(sum(gaps))


def training_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    facts = [data.claim_facts(row) for _, row in frame.iterrows()]
    return features(facts), frame[config.LABEL].eq("Y").to_numpy().astype(int)


def out_of_fold_report(x: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    p = cross_val_predict(new_model(), x, y, cv=folds, method="predict_proba")[:, 1]
    major = (x["incident_severity"] == "Major Damage").to_numpy()
    return {
        "auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
        "auc_within_major_damage": roc_auc_score(y[major], p[major]),
        "share_scoring_70_or_more": float((p >= 0.70).mean()),
    }


def fit(train_path: Path = config.TRAIN_CSV, model_path: Path = config.MODEL_PATH) -> dict:
    x, y = training_data(data.read_claims_csv(train_path))
    report = out_of_fold_report(x, y)
    model = new_model().fit(x, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"model": model, "train_sha256": data.sha256_file(train_path), "report": report}
    model_path.write_bytes(pickle.dumps(saved))
    return report


@functools.cache
def load(model_path: Path = config.MODEL_PATH, train_path: Path = config.TRAIN_CSV) -> Pipeline:
    saved = pickle.loads(model_path.read_bytes())
    if saved["train_sha256"] != data.sha256_file(train_path):
        raise RuntimeError(f"{model_path} was fitted on different data: run `--fit` again")
    return saved["model"]


def model_scores(facts: list[ClaimFacts], model: Pipeline | None = None) -> list[int]:
    model = model or load()
    p = model.predict_proba(features(facts))[:, 1]
    return [round(100 * float(x)) for x in p]


def model_score(facts: ClaimFacts, model: Pipeline | None = None) -> int:
    return model_scores([facts], model)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the classifier on the train split.")
    parser.add_argument("--fit", action="store_true", help="fit, report and save the model")
    if parser.parse_args().fit:
        report = fit()
        print(f"saved {config.MODEL_PATH.relative_to(config.ROOT)}")
        print("out-of-fold on train (5 folds):")
        for name, value in report.items():
            print(f"  {name}: {value:.3f}")


if __name__ == "__main__":
    main()
