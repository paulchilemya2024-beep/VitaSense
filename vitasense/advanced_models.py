"""Advanced candidate definitions and fold-local class weighting."""
from collections import Counter
from itertools import product
from .models import MixedNaiveBayes
from .schema import CATEGORIES, LABELS


def class_weights(y, strength):
    """Inverse-frequency weights tempered by strength: 0=none, 1=balanced."""
    if not y or not 0 <= strength <= 1:
        raise ValueError("nonempty labels and strength in [0,1] required")
    counts = Counter(y)
    raw = {c: (len(y)/(len(counts)*n))**strength for c,n in counts.items()}
    avg = sum(raw[c] for c in y)/len(y)
    return [raw[c]/avg for c in y]


def standard_candidates():
    # Include the two v0.2 fixed NB configurations in the search space.
    return {"mixed_nb": [
        {"alpha": alpha, "prior_power": power, "var_smoothing": 1e-9}
        for alpha, power in product((1.0, 0.3, 3.0), (1.0, 0.0))
    ] + [
        {"alpha": 1.0, "prior_power": 0.5, "var_smoothing": 1e-4},
        {"alpha": 1.0, "prior_power": 0.0, "var_smoothing": 1e-4},
    ]}


def candidate_space(engine):
    if engine not in ("stdlib", "advanced"):
        raise ValueError("unknown tuning engine")
    result = standard_candidates()
    if engine == "advanced":
        # Explicit grids keep compute bounded and experiments reproducible.
        result["xgboost"] = [
            {"max_depth": depth, "learning_rate": rate, "n_estimators": trees,
             "weight_strength": strength}
            for depth,rate,trees in ((3,0.05,100),(5,0.08,150))
            for strength in (0.0, 1.0)
        ]
        result["catboost"] = [
            {"depth": depth, "learning_rate": rate, "iterations": trees,
             "weight_strength": strength}
            for depth,rate,trees in ((4,0.05,100),(6,0.08,150))
            for strength in (0.0, 1.0)
        ]
    return result


def make_advanced_factory():
    """Load optional libraries only for the advanced engine."""
    try:
        import numpy as np
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
        from xgboost import XGBClassifier
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError("Advanced engine requires requirements-advanced.txt") from exc

    class Booster:
        def __init__(self, family, features, params, seed):
            self.family, self.features = family, tuple(features)
            self.params = dict(params)
            self.strength = self.params.pop("weight_strength")
            self.cat_cols = [c for c in self.features if c in CATEGORIES]
            self.num_cols = [c for c in self.features if c not in CATEGORIES]
            self.labels = list(LABELS)
            self.classes = list(LABELS)
            self.encoder = None
            if family == "xgboost":
                self.encoder = ColumnTransformer([
                    ("num", SimpleImputer(strategy="median"), self.num_cols),
                    ("cat", Pipeline([
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                    ]), self.cat_cols)
                ])
                self.model = XGBClassifier(**self.params, objective="multi:softprob",
                    num_class=len(self.labels), eval_metric="mlogloss",
                    random_state=seed, n_jobs=1, tree_method="hist")
            elif family == "catboost":
                self.model = CatBoostClassifier(**self.params, loss_function="MultiClass",
                    random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False)
            else:
                raise ValueError("unknown booster family")

        def frame(self, rows):
            frame = pd.DataFrame([{k:r[k] for k in self.features} for r in rows], columns=self.features)
            for col in self.cat_cols:
                frame[col] = frame[col].astype(str)
            return frame

        def fit(self, rows, y):
            x = self.frame(rows)
            targets = np.array([self.labels.index(v) for v in y], dtype=int)
            weights = np.array(class_weights(y, self.strength), dtype=float)
            if self.encoder is not None:
                self.model.fit(self.encoder.fit_transform(x), targets, sample_weight=weights)
            else:
                self.model.fit(x, targets, sample_weight=weights, cat_features=self.cat_cols)
            return self

        def log_scores(self, rows):
            x = self.frame(rows)
            if self.encoder is not None:
                x = self.encoder.transform(x)
            p = np.asarray(self.model.predict_proba(x), dtype=float)
            classes = [int(i) for i in self.model.classes_]
            if set(classes) != set(range(len(self.labels))):
                raise RuntimeError("unexpected fitted class order")
            p = p[:, [classes.index(i) for i in range(len(self.labels))]]
            return np.log(np.clip(p, 1e-15, 1.0)).tolist()

        def predict(self, rows):
            x = self.frame(rows)
            if self.encoder is not None:
                x = self.encoder.transform(x)
            indices = np.asarray(self.model.predict(x)).reshape(-1)
            return [self.labels[int(i)] for i in indices]

    return lambda family, features, params, seed: Booster(family, features, params, seed)


def build_model(family, features, params, seed, advanced_factory=None):
    if family == "mixed_nb":
        return MixedNaiveBayes(features, **params)
    if advanced_factory is None:
        raise RuntimeError("Advanced model factory not available")
    return advanced_factory(family, features, params, seed)

