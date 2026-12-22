"""Small, auditable fallback baselines. Fitting never sees validation data."""
import math
from collections import Counter
from statistics import mean, pvariance
from .schema import CATEGORIES, TARGET, LABELS

class MostFrequent:
    def fit(self, rows, y):
        counts = Counter(y)
        self.label = min(counts, key=lambda c: (-counts[c], c))
        return self

    def predict(self, rows):
        return [self.label for _ in rows]


class MixedNaiveBayes:
    """Gaussian continuous features + Laplace-smoothed categorical/binary fields."""
    def __init__(self, features, balanced=False, alpha=1.0, prior_power=None, var_smoothing=1e-9, rare_multiplier=1.0):
        self.features = tuple(features)
        self.balanced = balanced
        self.alpha = alpha
        self.prior_power = (0.0 if balanced else 1.0) if prior_power is None else prior_power
        self.var_smoothing = var_smoothing
        self.rare_multiplier = rare_multiplier
        if not math.isfinite(rare_multiplier) or rare_multiplier <= 0:
            raise ValueError("rare_multiplier must be finite and positive")
        if not 0 <= self.prior_power <= 1 or var_smoothing <= 0:
            raise ValueError("invalid prior_power or var_smoothing")
        if alpha <= 0:
            raise ValueError("alpha must be positive")

    def fit(self, rows, y):
        if not rows or len(rows) != len(y):
            raise ValueError("invalid training rows")
        self.classes = sorted(set(y))
        self.counts = Counter(y)
        self.categorical = {k for k in self.features if k in CATEGORIES or k.startswith("has_")}
        # Fit vocabulary, variance floors and class distributions on training fold only.
        self.vocab = {k: {r[k] for r in rows} for k in self.categorical}
        self.stats, self.cat_stats = {}, {}
        floors = {k: max(pvariance([r[k] for r in rows]) * self.var_smoothing, 1e-9)
                  for k in self.features if k not in self.categorical}
        self.prior = {}
        prior_weights = {c: n ** self.prior_power * (self.rare_multiplier if c in ("Night_Blindness","Scurvy") else 1.0) for c,n in self.counts.items()}
        normalizer = sum(prior_weights.values())
        for label in self.classes:
            group = [r for r, c in zip(rows, y) if c == label]
            self.prior[label] = prior_weights[label] / normalizer
            for k in self.features:
                values = [r[k] for r in group]
                if k in self.categorical:
                    self.cat_stats[label,k] = Counter(values)
                else:
                    self.stats[label,k] = (mean(values), max(pvariance(values), floors[k]))
        return self

    def log_contributions(self, row, label):
        terms = {}
        for k in self.features:
            if k in self.categorical:
                denom = self.counts[label] + self.alpha * (len(self.vocab[k])+1)
                terms[k] = math.log((self.cat_stats[label,k][row[k]] + self.alpha)/denom)
            else:
                mu, var = self.stats[label,k]
                terms[k] = -0.5*(math.log(2*math.pi*var) + (row[k]-mu)**2/var)
        return terms

    def log_scores(self, rows):
        return [[math.log(self.prior[c]) + sum(self.log_contributions(row,c).values())
                 for c in self.classes] for row in rows]

    def predict(self, rows):
        return [self.classes[max(range(len(scores)), key=lambda j: (scores[j], -j))]
                for scores in self.log_scores(rows)]

    def explain_pair(self, row, preferred, alternative):
        """Exact uncalibrated log posterior odds decomposition."""
        if preferred == alternative:
            raise ValueError("choose two different classes")
        a, b = self.log_contributions(row,preferred), self.log_contributions(row,alternative)
        prior = math.log(self.prior[preferred])-math.log(self.prior[alternative])
        terms = {k:a[k]-b[k] for k in self.features}
        return {"preferred":preferred,"alternative":alternative,"prior_log_odds":prior,
                "feature_log_odds":terms,"total_log_odds":prior+sum(terms.values())}



def standard_models():
    return {
        "dummy_most_frequent": lambda features, seed: MostFrequent(),
        "mixed_nb": lambda features, seed: MixedNaiveBayes(features),
        "mixed_nb_balanced": lambda features, seed: MixedNaiveBayes(features, balanced=True),
    }


def sklearn_models():
    """Optional conventional models. Import lazily so stdlib remains usable."""
    try:
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as exc:
        raise RuntimeError("Install optional requirements-ml.txt before using --engine sklearn") from exc

    class Adapter:
        def __init__(self, features, classifier):
            self.features = tuple(features)
            cats = [k for k in features if k in CATEGORIES]
            nums = [k for k in features if k not in CATEGORIES]
            self.pipeline = Pipeline([
                ("preprocess", ColumnTransformer([
                    ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                                          ("scale", StandardScaler())]), nums),
                    ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                               ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cats)
                ])),
                ("classifier", classifier)
            ])

        def _frame(self, rows):
            return pd.DataFrame([{k: r[k] for k in self.features} for r in rows], columns=self.features)

        def fit(self, rows, y):
            self.pipeline.fit(self._frame(rows), y)
            return self

        def predict(self, rows):
            return self.pipeline.predict(self._frame(rows)).tolist()

    return {
        "logistic_regression": lambda f,s: Adapter(f, LogisticRegression(max_iter=1500, random_state=s)),
        "logistic_regression_balanced": lambda f,s: Adapter(f, LogisticRegression(max_iter=1500, class_weight="balanced", random_state=s)),
        "random_forest_balanced": lambda f,s: Adapter(f, RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample", random_state=s, n_jobs=1)),
        "hist_gradient_boosting": lambda f,s: Adapter(f, HistGradientBoostingClassifier(max_iter=100, random_state=s)),
    }



