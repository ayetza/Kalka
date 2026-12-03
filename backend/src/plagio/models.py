"""Clasificadores, ensamble ponderado, calibración y umbral."""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import logit, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

EPS = 1e-6


def model_zoo(seed: int = 42) -> dict[str, dict[str, object]]:
    """Modelos por familia. Hiperparámetros iniciales: AJUSTARLOS con los datos reales."""
    return {
        "tfidf": {
            "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
            "lgbm": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1),
        },
        "emb": {
            "xgb": XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=-1,
            ),
            # SVC con kernel no escala a ~290 mil pares; LinearSVC calibrado sí.
            "svc": make_pipeline(StandardScaler(), CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=5000), cv=3)),
        },
        "syntax": {
            "lgbm": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=seed, verbose=-1),
        },
    }


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Umbral de la ROC que maximiza TPR − FPR."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0.0, 1.0))


def f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Umbral de la rejilla [0.05, 0.95] con mayor F1."""
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, p >= t) for t in grid])])


class WeightedEnsemble:
    """Con pesos aprendidos y probabilidad calibrada.

    - Cada familia de features entrena sus clasificadores.
    - La mitad A de validación aprende los pesos (minimiza log-loss).
    - La mitad B calibra la probabilidad (Platt) y elige el umbral (ROC/Youden).
    El conjunto de prueba no se toca aquí.
    """

    def __init__(self, families: tuple[str, ...] = ("tfidf", "emb", "syntax"), threshold_method: str = "youden", seed: int = 42):
        self.families = tuple(families)
        self.threshold_method = threshold_method
        self.seed = seed
        self.models: dict[str, object] = {}
        self.weights: dict[str, float] = {}
        self.calibrator: LogisticRegression | None = None
        self.threshold = 0.5

    def _member_probs(self, feats: dict[str, np.ndarray]) -> np.ndarray:
        cols = []
        for key, model in self.models.items():
            fam = key.split("/")[0]
            cols.append(model.predict_proba(feats[fam])[:, 1])
        return np.column_stack(cols)

    def fit(self, feats_tr, y_tr, feats_val, y_val, verbose: bool = True) -> "WeightedEnsemble":
        zoo = model_zoo(self.seed)
        for fam in self.families:
            for name, model in zoo[fam].items():
                if verbose:
                    print(f"  entrenando {fam}/{name} ...", flush=True)
                model.fit(feats_tr[fam], y_tr)
                self.models[f"{fam}/{name}"] = model

        idx = np.arange(len(y_val))
        ia, ib = train_test_split(idx, test_size=0.5, stratify=y_val, random_state=self.seed)
        P = self._member_probs(feats_val)

        # pesos (softmax para que sean >= 0 y sumen 1)
        Pa, ya = P[ia], y_val[ia]

        def loss(z):
            return log_loss(ya, np.clip(Pa @ softmax(z), EPS, 1 - EPS))

        z = minimize(loss, np.zeros(P.shape[1]), method="Nelder-Mead", options={"maxiter": 2000}).x
        w = softmax(z)
        self.weights = dict(zip(self.models.keys(), map(float, w)))

        # calibración Platt + umbral con la mitad B
        raw_b = np.clip(P[ib] @ w, EPS, 1 - EPS)
        self.calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(logit(raw_b)[:, None], y_val[ib])
        cal_b = self.calibrator.predict_proba(logit(raw_b)[:, None])[:, 1]
        pick = youden_threshold if self.threshold_method == "youden" else f1_threshold
        self.threshold = pick(y_val[ib], cal_b)
        return self

    def predict_proba_raw(self, feats) -> np.ndarray:
        """Promedio ponderado de los miembros, antes de la calibración de Platt."""
        w = np.array(list(self.weights.values()))
        return np.clip(self._member_probs(feats) @ w, EPS, 1 - EPS)

    def predict_proba(self, feats) -> np.ndarray:
        """Probabilidad calibrada de copia."""
        raw = self.predict_proba_raw(feats)
        return self.calibrator.predict_proba(logit(raw)[:, None])[:, 1]

    def predict(self, feats) -> np.ndarray:
        """1 si la probabilidad calibrada alcanza `threshold`."""
        return (self.predict_proba(feats) >= self.threshold).astype(int)

    def family_weights(self) -> dict[str, float]:
        """Suma de los pesos de los miembros de cada familia."""
        out: dict[str, float] = {}
        for key, w in self.weights.items():
            fam = key.split("/")[0]
            out[fam] = out.get(fam, 0.0) + w
        return out
