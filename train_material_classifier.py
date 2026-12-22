"""Entraînement du classifieur de matériau de toiture (SVM à noyau RBF).

L'évaluation est une validation croisée groupée par quartier (group_id), répétée
5 fois : un toit et ses voisins ne sont jamais à la fois en entraînement et en test.
Une seconde évaluation laisse une ville entière de côté. Le modèle enregistré est
ensuite entraîné sur toutes les données (doublons retirés).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# features.py vit dans training/ alors que ce script est pense pour tourner
# depuis la racine du projet (DATASET et REGISTRY_FILE ci-dessous sont des
# chemins relatifs a la racine) -- meme fix que build_training_dataset.py :
# on ajoute training/ au sys.path pour que l'import fonctionne sans deplacer
# features.py ni changer les chemins relatifs existants.
_TRAINING_DIR = Path(__file__).resolve().parent / "training"
if _TRAINING_DIR.is_dir() and str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from features import FEATURE_NAMES, FEATURE_SET_VERSION

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATASET = Path("datasets/materials_v1.parquet")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "material_classifier_v2_svm.joblib"
REGISTRY_FILE = Path("training/model_registry_svm.json")

RANDOM_STATE = 42


def _check_feature_version(dataset_path: Path) -> None:
    version_file = dataset_path.parent / f"{dataset_path.stem}.feature_version.txt"
    if not version_file.exists():
        logger.warning("Aucun fichier de version de features trouvé à côté de %s ; "
                        "impossible de vérifier la compatibilité.", dataset_path)
        return
    dataset_version = version_file.read_text().strip()
    if dataset_version != FEATURE_SET_VERSION:
        raise RuntimeError(
            f"Le dataset a été construit avec feature_set_version={dataset_version}, "
            f"mais le code actuel utilise FEATURE_SET_VERSION={FEATURE_SET_VERSION}. "
            "Reconstruire le dataset (build_training_dataset.py) avant d'entraîner."
        )


def _group_split(df: pd.DataFrame, group_col: str, test_size: float, random_state: int):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    idx_a, idx_b = next(splitter.split(df, groups=df[group_col]))
    return df.iloc[idx_a], df.iloc[idx_b]


def build_model():
    return make_pipeline(
        StandardScaler(),
        SVC(C=3, gamma=0.07, probability=True, class_weight="balanced", random_state=RANDOM_STATE),
    )


def _evaluate(X, y, splits):
    """Retourne les vraies classes et les prédictions cumulées sur tous les découpages."""
    truth, pred = [], []
    for train_idx, test_idx in splits:
        model = build_model().fit(X[train_idx], y[train_idx])
        pred.extend(model.predict(X[test_idx]))
        truth.extend(y[test_idx])
    return truth, pred


def main() -> None:
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset introuvable : {DATASET}. Lancer build_training_dataset.py d'abord.")

    _check_feature_version(DATASET)
    df = pd.read_parquet(DATASET)

    missing_cols = set(FEATURE_NAMES + ["material", "group_id", "city"]) - set(df.columns)
    if missing_cols:
        raise RuntimeError(f"Colonnes manquantes dans le dataset : {missing_cols}")

    df = df.drop_duplicates(FEATURE_NAMES + ["material"]).reset_index(drop=True)
    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df["material"].to_numpy(dtype=object)
    groups = df["group_id"].to_numpy(dtype=object)

    truth, pred = [], []
    for seed in range(5):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)
        t, p = _evaluate(X, y, folds)
        truth += t
        pred += p
    report = classification_report(truth, pred, output_dict=True, zero_division=0)
    logger.info("Validation croisée par quartiers :\n%s", classification_report(truth, pred, zero_division=0))

    t, p = _evaluate(X, y, LeaveOneGroupOut().split(X, y, df["city"].to_numpy(dtype=object)))
    unseen_city = accuracy_score(t, p)
    logger.info("Exactitude sur une ville jamais vue : %.3f", unseen_city)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(build_model().fit(X, y), MODEL_FILE)
    model_hash = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:16]

    registry = {
        "model_version": "2.0-svm",
        "dataset_version": "v1",
        "feature_set_version": FEATURE_SET_VERSION,
        "date": str(date.today()),
        "model_file": MODEL_FILE.name,
        "model_hash": model_hash,
        "hyperparameters": {"kernel": "rbf", "C": 3, "gamma": 0.07},
        "samples": len(df),
        "split_method": "StratifiedGroupKFold 5 x 5 sur group_id",
        "metrics": {
            "accuracy": report["accuracy"],
            "accuracy_unseen_city": unseen_city,
            "macro avg": report["macro avg"],
            "per_class": {c: report[c] for c in sorted(set(y))},
        },
    }
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
    logger.info("Modèle et registre sauvegardés (%s, hash=%s).", MODEL_FILE, model_hash)


if __name__ == "__main__":
    main()
