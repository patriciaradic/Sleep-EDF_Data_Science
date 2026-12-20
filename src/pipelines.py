"""Pipeline za standardizaciju, (opcionalno) PCA i balansiranje klasa.

Sve što se uklapa na podacima (scaler, PCA, uzorkovanje) nalazi se *unutar*
``imblearn.pipeline.Pipeline``, pa se pri unakrsnoj validaciji uklapa isključivo
na trening dijelu svakog folda. Uzorkovanje se primjenjuje samo pri ``fit``,
nikad pri ``predict``, pa test podaci zadržavaju prirodnu raspodjelu.

Varijante balansiranja (``balancing``):
    "none"          bez balansiranja
    "class_weight"  težine klasa (``class_weight="balanced"``)
    "random_over"   RandomOverSampler
    "random_under"  RandomUnderSampler
    "smote"         SMOTE
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler

BALANCING = ("none", "class_weight", "random_over", "random_under", "smote")


class BalancedSampleWeight(ClassifierMixin, BaseEstimator):
    """Dodaje ``class_weight="balanced"`` modelima koji ga nemaju (npr. XGBoost).

    Težine se računaju iz ``y`` koji ``fit`` dobije (trening dio folda), pa nema
    curenja iz test dijela. Hiperparametri modela su dostupni kao ``estimator__*``.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def make_pipeline(model, balancing: str = "none", scale: bool = True,
                  pca: float | int | None = None, random_state: int = 42) -> Pipeline:
    """Sastavlja pipeline: scaler -> [PCA] -> [uzorkovanje] -> model.

    Redoslijed je bitan: scaler ide prije PCA-a i SMOTE-a (obje metode ovise o
    udaljenostima), a uzorkovanje nakon njih, neposredno prije modela.

    Parametri
    ---------
    pca : None (bez PCA), ``int`` (broj komponenti) ili ``float`` u (0, 1)
        (udio objašnjene varijance).
    """
    if balancing not in BALANCING:
        raise ValueError(f"balancing mora biti jedan od {BALANCING}, dobiveno {balancing!r}")

    model = clone(model)
    sampler = {
        "random_over": RandomOverSampler(random_state=random_state),
        "random_under": RandomUnderSampler(random_state=random_state),
        "smote": SMOTE(random_state=random_state),
    }.get(balancing)

    if balancing == "class_weight":
        if "class_weight" in model.get_params():
            model.set_params(class_weight="balanced")
        else:
            model = BalancedSampleWeight(model)

    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, random_state=random_state)))
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return Pipeline(steps)


def adapt_grid(pipe: Pipeline, grid: dict) -> dict:
    """Prilagođava nazive hiperparametara ``model__x`` -> ``model__estimator__x``
    ako je model omotan u ``BalancedSampleWeight``. Tako se ista mreža može
    koristiti za sve varijante balansiranja."""
    if not isinstance(pipe.named_steps["model"], BalancedSampleWeight):
        return grid
    return {(k.replace("model__", "model__estimator__", 1) if k.startswith("model__") else k): v
            for k, v in grid.items()}
