"""Base learners, the RFECV selector and the stacking ensemble pipeline."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.feature_selection import RFECV
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from t2d.features import ClinicalFeatureEngineer

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - optional dependency
    LGBMClassifier = None


def base_learners(random_state=42):
    """Heterogeneous level-0 learners for the stack."""
    learners = {
        "lr": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
        # Platt-scaled RBF SVM (replacement for the deprecated SVC(probability=True)).
        "svm": CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_state),
            method="sigmoid",
            ensemble=False,
        ),
        "knn": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "nb": GaussianNB(),
        "dt": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=random_state),
        "rf": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=random_state
        ),
        "et": ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=random_state
        ),
        "gb": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=random_state),
    }
    if XGBClassifier is not None:
        learners["xgb"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        )
    if LGBMClassifier is not None:
        learners["lgbm"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            class_weight="balanced",
            verbose=-1,
            n_jobs=-1,
            random_state=random_state,
        )
    return learners


def rfecv_estimator(name="rf", random_state=42):
    """Estimator used to rank features inside RFECV (must expose coef_ or feature_importances_)."""
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=random_state)
    if name == "et":
        return ExtraTreesClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=random_state)
    if name == "lr":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    if name == "gb":
        return GradientBoostingClassifier(random_state=random_state)
    raise ValueError(f"Unknown RFECV estimator: {name!r} (choose rf, et, lr or gb)")


def build_rfecv(estimator="rf", cv_folds=5, scoring="roc_auc", min_features=3, random_state=42):
    return RFECV(
        estimator=rfecv_estimator(estimator, random_state),
        step=1,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
        scoring=scoring,
        min_features_to_select=min_features,
        n_jobs=-1,
    )


def build_stacking(learner_names=None, cv_folds=5, random_state=42):
    """Stacking ensemble: level-0 out-of-fold probabilities -> logistic regression meta-learner."""
    learners = base_learners(random_state)
    if learner_names is None:
        learner_names = [n for n in ("lr", "svm", "knn", "rf", "et", "gb", "xgb", "lgbm") if n in learners]
    unknown = set(learner_names) - set(learners)
    if unknown:
        raise ValueError(f"Unknown base learners: {sorted(unknown)}")
    return StackingClassifier(
        estimators=[(n, learners[n]) for n in learner_names],
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
        stack_method="predict_proba",
        n_jobs=-1,
    )


IMPUTERS = ("median", "median_indicator", "iterative", "knn")


def build_imputer(strategy="median", random_state=42):
    """Missing-value handling compared in the missingness sensitivity analysis."""
    if strategy == "median":
        return SimpleImputer(strategy="median")
    if strategy == "median_indicator":
        # Adds a 0/1 "missingindicator_<feature>" column for every feature with missing values.
        return SimpleImputer(strategy="median", add_indicator=True)
    if strategy == "iterative":
        return IterativeImputer(max_iter=20, sample_posterior=False, random_state=random_state)
    if strategy == "knn":
        return KNNImputer(n_neighbors=10)
    raise ValueError(f"Unknown imputer: {strategy!r} (choose from {IMPUTERS})")


def build_pipeline(classifier, use_rfecv=True, engineer_features=True, rfecv_kwargs=None, imputer="median"):
    """Imputation -> feature engineering -> scaling -> [RFECV] -> classifier.

    Every step is fitted inside the pipeline, so cross-validation of the whole
    pipeline never lets test-fold information leak into imputation, scaling or
    feature selection.
    """
    steps = [
        ("impute", build_imputer(imputer)),
        ("engineer", ClinicalFeatureEngineer(enabled=engineer_features)),
        ("scale", StandardScaler()),
    ]
    if use_rfecv:
        steps.append(("rfecv", build_rfecv(**(rfecv_kwargs or {}))))
    steps.append(("clf", classifier))
    return Pipeline(steps).set_output(transform="pandas")


def selected_features(fitted_pipeline):
    """Names of the features reaching the classifier (those kept by RFECV, if present)."""
    return list(fitted_pipeline[:-1].get_feature_names_out())


class NestedStackingRFECV(BaseEstimator, ClassifierMixin):
    """Stacking + RFECV with preprocessing and feature selection refitted in every internal fold.

    The standard pipeline (impute -> engineer -> scale -> RFECV -> StackingClassifier) fits
    preprocessing and RFECV once on the whole training set; the stack's internal out-of-fold
    predictions are then made on features chosen with those internal held-out rows. This
    estimator removes that optimism: for each internal fold it fits imputation, feature
    engineering, scaling and RFECV on the internal training rows only, fits the base learners
    there and predicts the internal held-out rows. The meta-learner is trained on those
    predictions; the deployed base learners are then refitted on all rows with a selector fitted
    on all rows. Outer test data never enter any step.
    """

    def __init__(self, learner_names=None, cv_folds=5, imputer="median", rfecv_kwargs=None, random_state=42):
        self.learner_names = learner_names
        self.cv_folds = cv_folds
        self.imputer = imputer
        self.rfecv_kwargs = rfecv_kwargs
        self.random_state = random_state

    def _front(self):
        kw = {"random_state": self.random_state, **(self.rfecv_kwargs or {})}
        return Pipeline(
            [
                ("impute", build_imputer(self.imputer)),
                ("engineer", ClinicalFeatureEngineer()),
                ("scale", StandardScaler()),
                ("rfecv", build_rfecv(**kw)),
            ]
        ).set_output(transform="pandas")

    def _learners(self):
        learners = base_learners(self.random_state)
        names = self.learner_names or [n for n in ("lr", "svm", "knn", "rf", "et", "gb", "xgb", "lgbm") if n in learners]
        return [(n, learners[n]) for n in names]

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        names = [n for n, _ in self._learners()]
        meta_X = np.zeros((len(y), len(names)))
        self.inner_selected_ = []
        cv = StratifiedKFold(self.cv_folds, shuffle=True, random_state=self.random_state)
        for tr, te in cv.split(X, y):
            front = self._front().fit(X.iloc[tr], y[tr])
            Z_tr, Z_te = front.transform(X.iloc[tr]), front.transform(X.iloc[te])
            self.inner_selected_.append(list(Z_tr.columns))
            for j, (_, est) in enumerate(self._learners()):
                meta_X[te, j] = clone(est).fit(Z_tr, y[tr]).predict_proba(Z_te)[:, 1]
        self.meta_ = LogisticRegression(max_iter=2000, class_weight="balanced").fit(meta_X, y)
        self.front_ = self._front().fit(X, y)
        Z = self.front_.transform(X)
        self.selected_features_ = list(Z.columns)
        self.base_ = [clone(est).fit(Z, y) for _, est in self._learners()]
        return self

    def predict_proba(self, X):
        Z = self.front_.transform(X)
        meta_X = np.column_stack([m.predict_proba(Z)[:, 1] for m in self.base_])
        return self.meta_.predict_proba(meta_X)

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
