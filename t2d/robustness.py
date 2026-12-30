"""Robustness analyses requested in the methodological review.

Every stage reuses the development/hold-out split, the 5 x 10 repeated stratified folds and
the corrected resampled statistics of ``t2d.analysis``, so each result is paired fold by fold
with the main analysis (same folds; the first r repeats of RepeatedStratifiedKFold do not
depend on the total number of repeats).

Stages (outputs under results/robustness/<dataset>/):

    nested     Fully nested stacking + RFECV: imputation, feature engineering, scaling and
               RFECV refitted inside every internal stacking fold (NestedStackingRFECV),
               compared with the standard pipeline on the same outer folds, plus hold-out.
    ablation   Glucose ablation: glucose and every glucose-derived feature removed.
    selection  Alternative selectors: RFECV with the one-standard-error rule, and stability
               selection (randomised L1 logistic regression on half-samples).
    stability  Selection stability (Nogueira index, pairwise Jaccard) for every selector, and
               redundancy (Spearman correlation) of the engineered candidate features.
    recal      Logistic recalibration fitted on development out-of-fold predictions and applied
               to the hold-out: calibration and decision curves before and after.
    weights    NHANES only: hold-out and out-of-fold ROC-AUC weighted by the OGTT subsample
               weights (WTSOG2YR), against the unweighted values.

    python -m t2d.robustness --dataset pima --stage nested
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

import t2d.analysis as A
from t2d.evaluation import classification_metrics, preprocessing_only
from t2d.features import DERIVED
from t2d.models import NestedStackingRFECV, base_learners, build_pipeline, build_stacking, rfecv_estimator
from t2d.stats import (
    _logit,
    calibration_intercept_slope,
    corrected_paired_ttest,
    corrected_t_interval,
    delong_test,
    net_benefit,
)

SEED = A.SEED
GLUCOSE_DERIVED = [name for name, needs, _ in DERIVED if "Glucose" in needs]


def folds(X, y, n_repeats):
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=n_repeats, random_state=SEED)
    for j, (tr, te) in enumerate(cv.split(X, y)):
        yield j // 10 + 1, j % 10 + 1, tr, te


def score(y, proba):
    m = classification_metrics(y, (proba >= 0.5).astype(int), proba)
    m["brier"] = brier_score_loss(y, proba)
    return m


def done_folds(path):
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    return set(zip(d.repeat, d.fold))


def append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def paired_summary(df, reference, out_csv, n_dev, keys=("variant",)):
    """Corrected CI per variant, and corrected paired test against the reference fold metrics."""
    n_tr, n_te = n_dev * 0.9, n_dev * 0.1
    rows = []
    for key, g in df.groupby(list(keys)):
        g = g.sort_values(["repeat", "fold"])
        ref = reference.merge(g[["repeat", "fold"]], on=["repeat", "fold"]).sort_values(["repeat", "fold"])
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row.update({"n_folds": len(g), "n_features": g.n_features.mean()})
        for m in ("roc_auc", "mcc", "recall", "specificity", "brier"):
            mean, lo, hi = corrected_t_interval(g[m], n_tr, n_te)
            row.update({f"{m}_mean": mean, f"{m}_lo": lo, f"{m}_hi": hi})
        for m in ("roc_auc", "brier"):
            d, _, p = corrected_paired_ttest(g[m].values, ref[m].values, n_tr, n_te)
            row.update({f"{m}_ref": ref[m].mean(), f"{m}_diff": d, f"{m}_p": p})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return pd.DataFrame(rows)


def main_fold_metrics(model, rfecv):
    d = pd.read_csv(main_dir() / "cv_fold_metrics.csv")
    return d[(d.model == model) & (d.rfecv == rfecv)]


def main_dir():
    return Path("results/revision" if A.DATASET == "pima" else "results/external_nhanes")


# ------------------------------------------------------------------------ nested
def stage_nested(out, n_repeats):
    X, X_ho, y, y_ho = A.split()
    path = out / "nested_fold_metrics.csv"
    have = done_folds(path)
    for repeat, fold, tr, te in folds(X, y, n_repeats):
        if (repeat, fold) in have:
            continue
        m = NestedStackingRFECV(random_state=SEED).fit(X.iloc[tr], y.iloc[tr])
        proba = m.predict_proba(X.iloc[te])[:, 1]
        inner = [len(s) for s in m.inner_selected_]
        append(path, [{"variant": "stacking_rfecv_fully_nested", "repeat": repeat, "fold": fold,
                       "n_features": len(m.selected_features_), "inner_sizes": " ".join(map(str, inner)),
                       **score(y.iloc[te], proba)}])
        A.log(f"nested repeat {repeat} fold {fold:>2}: outer {len(m.selected_features_)}, inner {inner}")
    df = pd.read_csv(path)
    paired_summary(df, main_fold_metrics("stacking", True), out / "nested_summary.csv", len(X))

    if not (out / "nested_holdout.csv").exists():
        m = NestedStackingRFECV(random_state=SEED).fit(X, y)
        p_nested = m.predict_proba(X_ho)[:, 1]
        ho = pd.read_csv(main_dir() / "holdout_predictions.csv", index_col=0)
        p_std = ho.loc[X_ho.index, "stacking_rfecv"].values
        d, z, p = delong_test(y_ho.values, p_nested, p_std)
        pd.DataFrame([{"auc_fully_nested": roc_auc_score(y_ho, p_nested), "auc_standard": roc_auc_score(y_ho, p_std),
                       "auc_diff": d, "delong_p": p, "n_features": len(m.selected_features_),
                       "features": " ".join(m.selected_features_),
                       "max_abs_proba_diff": float(np.abs(p_nested - p_std).max())}]).to_csv(
            out / "nested_holdout.csv", index=False)
    A.log("nested written")


# ---------------------------------------------------------------------- ablation
def stage_ablation(out, n_repeats):
    X, _, y, _ = A.split()
    Xa = X.drop(columns=["Glucose"])  # glucose-derived features are then not generated
    learners = base_learners(SEED)
    template = build_pipeline(build_stacking(random_state=SEED), rfecv_kwargs={"random_state": SEED})
    prep_t, sel_t = preprocessing_only(template), template.named_steps["rfecv"]
    path = out / "ablation_fold_metrics.csv"
    have = done_folds(path)
    for repeat, fold, tr, te in folds(Xa, y, n_repeats):
        if (repeat, fold) in have:
            continue
        prep = clone(prep_t)
        Z_tr, Z_te = prep.fit_transform(Xa.iloc[tr], y.iloc[tr]), prep.transform(Xa.iloc[te])
        kept = list(clone(sel_t).fit(Z_tr, y.iloc[tr]).get_feature_names_out())
        rows = []
        for variant, cols, clf in (
            ("lr", list(Z_tr.columns), learners["lr"]),
            ("stacking", list(Z_tr.columns), template.named_steps["clf"]),
            ("stacking_rfecv", kept, template.named_steps["clf"]),
        ):
            proba = clone(clf).fit(Z_tr[cols], y.iloc[tr]).predict_proba(Z_te[cols])[:, 1]
            rows.append({"variant": variant, "repeat": repeat, "fold": fold, "n_features": len(cols),
                         "features": " ".join(cols), **score(y.iloc[te], proba)})
        append(path, rows)
        A.log(f"ablation repeat {repeat} fold {fold:>2}: {Z_tr.shape[1]} candidates, RFECV kept {len(kept)}")
    df = pd.read_csv(path)
    n_tr, n_te = len(X) * 0.9, len(X) * 0.1
    rows = []
    for variant, (model, rfecv) in {"lr": ("lr", False), "stacking": ("stacking", False),
                                    "stacking_rfecv": ("stacking", True)}.items():
        g = df[df.variant == variant].sort_values(["repeat", "fold"])
        full = main_fold_metrics(model, rfecv).merge(g[["repeat", "fold"]]).sort_values(["repeat", "fold"])
        row = {"variant": variant, "n_candidates": int(g.n_features.max()) if variant != "stacking_rfecv" else np.nan,
               "n_features": g.n_features.mean()}
        for m in ("roc_auc", "mcc", "brier"):
            mean, lo, hi = corrected_t_interval(g[m], n_tr, n_te)
            fm, flo, fhi = corrected_t_interval(full[m], n_tr, n_te)
            d, _, p = corrected_paired_ttest(g[m].values, full[m].values, n_tr, n_te)
            row.update({f"{m}_ablated": mean, f"{m}_ablated_lo": lo, f"{m}_ablated_hi": hi,
                        f"{m}_full": fm, f"{m}_full_lo": flo, f"{m}_full_hi": fhi, f"{m}_diff": d, f"{m}_p": p})
        rows.append(row)
    lr = df[df.variant == "lr"].sort_values(["repeat", "fold"])
    st = df[df.variant == "stacking_rfecv"].sort_values(["repeat", "fold"])
    d, _, p = corrected_paired_ttest(st.roc_auc.values, lr.roc_auc.values, n_tr, n_te)
    summary = pd.DataFrame(rows)
    summary["roc_auc_stack_rfecv_minus_lr_ablated"] = d
    summary["roc_auc_stack_rfecv_vs_lr_ablated_p"] = p
    summary.to_csv(out / "ablation_summary.csv", index=False)
    A.log("ablation written")


# --------------------------------------------------------------------- selection
def one_se_subset(rfecv, Z, y, seed):
    """Smallest subset whose mean inner-CV ROC-AUC is within one SE of the best (Breiman 1-SE rule)."""
    res = rfecv.cv_results_
    n = np.asarray(res["n_features"])
    mean, sd = np.asarray(res["mean_test_score"]), np.asarray(res["std_test_score"])
    k_folds = sum(k.startswith("split") and k.endswith("_test_score") for k in res)
    best = int(np.argmax(mean))
    bar = mean[best] - sd[best] / np.sqrt(k_folds)
    k = int(n[mean >= bar].min())
    rfe = RFE(rfecv_estimator("rf", seed), n_features_to_select=k, step=1).fit(Z, y)
    return list(Z.columns[rfe.support_])


def stability_selection(Z, y, seed, n_sub=100, C=0.05, threshold=0.6):
    """Meinshausen-Buhlmann stability selection with L1 logistic regression on half-samples.

    A feature is kept when it has a non-zero coefficient in at least `threshold` of the
    subsamples; at least the three most frequent features are kept (as RFECV's minimum).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    counts = np.zeros(Z.shape[1])
    for _ in range(n_sub):
        idx = np.concatenate([rng.choice(np.where(y == c)[0], (y == c).sum() // 2, replace=False) for c in (0, 1)])
        lr = LogisticRegression(penalty="l1", C=C, solver="liblinear", class_weight="balanced")
        counts += np.abs(lr.fit(Z.iloc[idx], y[idx]).coef_.ravel()) > 1e-8
    freq = counts / n_sub
    keep = freq >= threshold
    if keep.sum() < 3:
        keep = freq >= np.sort(freq)[-3]
    return list(Z.columns[keep])


def stage_selection(out, n_repeats):
    X, _, y, _ = A.split()
    learners = base_learners(SEED)
    template = build_pipeline(build_stacking(random_state=SEED), rfecv_kwargs={"random_state": SEED})
    prep_t, sel_t = preprocessing_only(template), template.named_steps["rfecv"]
    path, sel_path = out / "selection_fold_metrics.csv", out / "selection_features.csv"
    have = done_folds(path)
    for repeat, fold, tr, te in folds(X, y, n_repeats):
        if (repeat, fold) in have:
            continue
        prep = clone(prep_t)
        Z_tr, Z_te = prep.fit_transform(X.iloc[tr], y.iloc[tr]), prep.transform(X.iloc[te])
        rfecv = clone(sel_t).fit(Z_tr, y.iloc[tr])
        subsets = {"rfecv_1se": one_se_subset(rfecv, Z_tr, y.iloc[tr], SEED),
                   "stability_selection": stability_selection(Z_tr, y.iloc[tr], SEED + 1000 * repeat + fold)}
        rows, feats = [], []
        for selector, cols in subsets.items():
            feats += [{"repeat": repeat, "fold": fold, "selector": selector, "feature": f} for f in cols]
            for model, clf in (("lr", learners["lr"]), ("stacking", template.named_steps["clf"])):
                proba = clone(clf).fit(Z_tr[cols], y.iloc[tr]).predict_proba(Z_te[cols])[:, 1]
                rows.append({"variant": f"{model}+{selector}", "selector": selector, "model": model,
                             "repeat": repeat, "fold": fold, "n_features": len(cols), **score(y.iloc[te], proba)})
        append(sel_path, feats)
        append(path, rows)
        A.log(f"selection repeat {repeat} fold {fold:>2}: RFECV {rfecv.n_features_}, "
              f"1-SE {len(subsets['rfecv_1se'])}, stability {len(subsets['stability_selection'])}")
    df = pd.read_csv(path)
    lr_ref = main_fold_metrics("lr", False)
    paired_summary(df, lr_ref, out / "selection_summary_vs_lr.csv", len(X))
    st_ref = main_fold_metrics("stacking", True)
    paired_summary(df, st_ref, out / "selection_summary_vs_stacking_rfecv.csv", len(X))
    A.log("selection written")


# --------------------------------------------------------------------- stability
def nogueira(Z):
    """Nogueira et al. (2018) stability of feature selection; Z is subsets x features (0/1)."""
    Z = np.asarray(Z, dtype=float)
    M, d = Z.shape
    p = Z.mean(axis=0)
    kbar = Z.sum(axis=1).mean()
    denom = (kbar / d) * (1 - kbar / d)
    if denom == 0:
        return 1.0
    return 1 - (M / (M - 1) * p * (1 - p)).mean() / denom


def mean_jaccard(Z):
    Z = np.asarray(Z, dtype=bool)
    vals = []
    for i in range(len(Z)):
        for j in range(i + 1, len(Z)):
            u = (Z[i] | Z[j]).sum()
            vals.append((Z[i] & Z[j]).sum() / u if u else 1.0)
    return float(np.mean(vals))


def stage_stability(out):
    X, _, y, _ = A.split()
    candidates = list(preprocessing_only(build_pipeline(build_stacking())).fit_transform(X, y).columns)
    sets = pd.read_csv(main_dir() / "cv_selected_features.csv")
    sets["selector"] = sets.selector.map({"rf": "rfecv_rf", "lr": "rfecv_lr"})
    extra = out / "selection_features.csv"
    if extra.exists():
        sets = pd.concat([sets, pd.read_csv(extra)], ignore_index=True)
    rows, freq_rows = [], []
    for selector, g in sets.groupby("selector"):
        Z = (g.assign(v=1).pivot_table(index=["repeat", "fold"], columns="feature", values="v", fill_value=0)
             .reindex(columns=candidates, fill_value=0))
        per_repeat = [nogueira(Z.xs(r, level="repeat")) for r in sorted(g.repeat.unique())]
        sizes = Z.sum(axis=1)
        rows.append({"selector": selector, "n_subsets": len(Z), "n_candidates": len(candidates),
                     "size_mean": sizes.mean(), "size_min": sizes.min(), "size_max": sizes.max(),
                     "nogueira": nogueira(Z), "nogueira_repeat_min": min(per_repeat),
                     "nogueira_repeat_max": max(per_repeat), "jaccard_mean": mean_jaccard(Z),
                     "n_always": int((Z.mean() == 1).sum()), "n_never": int((Z.mean() == 0).sum())})
        freq_rows += [{"selector": selector, "feature": f, "frequency": v} for f, v in Z.mean().items()]
    pd.DataFrame(rows).to_csv(out / "stability_summary.csv", index=False)
    pd.DataFrame(freq_rows).to_csv(out / "stability_frequency.csv", index=False)

    # Redundancy among candidates: Spearman correlation on the imputed development set.
    Z = preprocessing_only(build_pipeline(build_stacking())).fit_transform(X, y)
    corr = Z.corr(method="spearman")
    corr.to_csv(out / "candidate_spearman.csv")
    pairs = [{"a": a, "b": b, "rho": corr.loc[a, b]} for i, a in enumerate(corr) for b in corr.columns[i + 1:]]
    pairs = pd.DataFrame(pairs).assign(abs_rho=lambda d: d.rho.abs()).sort_values("abs_rho", ascending=False)
    pairs.to_csv(out / "candidate_redundant_pairs.csv", index=False)
    A.log("stability written")


# ------------------------------------------------------------------------- recal
def fit_recalibration(y, proba):
    """Logistic recalibration p' = expit(a + b * logit(p)); returns (a, b)."""
    lp = _logit(proba)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def apply_recalibration(proba, a, b):
    return 1 / (1 + np.exp(-(a + b * _logit(proba))))


def stage_recal(out):
    _, X_ho, _, y_ho = A.split()
    oof = pd.read_csv(main_dir() / "cv_oof_predictions.csv.gz")
    ho = pd.read_csv(main_dir() / "holdout_predictions.csv", index_col=0)
    y = y_ho.values
    ts = np.round(np.arange(0.05, 0.81, 0.01), 2)
    rows, curves = [], {"threshold": ts}
    for name, (model, rfecv) in {"stacking_rfecv": ("stacking", True), "lr": ("lr", False)}.items():
        g = oof[(oof.model == model) & (oof.rfecv == rfecv)].groupby("index").agg(y=("y", "first"), p=("proba", "mean"))
        a, b = fit_recalibration(g.y.values, g.p.values)
        a0 = calibration_intercept_slope(g.y.values, g.p.values)[0]  # intercept-only update
        p_raw = ho.loc[X_ho.index, name].values
        versions = {"original": p_raw, "recalibrated": apply_recalibration(p_raw, a, b),
                    "intercept_only": apply_recalibration(p_raw, a0, 1.0)}
        for version, p in versions.items():
            ci, cs = calibration_intercept_slope(y, p)
            nb, all_ = net_benefit(y, p, ts)
            curves[f"{name}_{version}"] = nb
            sel = {t: nb[np.isclose(ts, t)][0] for t in (0.1, 0.2, 0.3, 0.4, 0.5)}
            ok = (nb > all_) & (nb > 0)
            # First unbroken run of thresholds at which the model beats both default strategies.
            useful = ts[np.argmax(ok):][np.cumprod(ok[np.argmax(ok):]).astype(bool)] if ok.any() else ts[:0]
            rows.append({"model": name, "version": version, "recal_a": a if version != "original" else np.nan,
                         "recal_b": (b if version == "recalibrated" else 1.0) if version != "original" else np.nan,
                         "auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p), "cal_intercept": ci,
                         "cal_slope": cs, "mean_predicted": p.mean(), "observed": y.mean(),
                         "useful_from": useful.min() if len(useful) else np.nan,
                         "useful_to": useful.max() if len(useful) else np.nan,
                         **{f"nb_{t:.1f}": v for t, v in sel.items()}})
        curves["treat_all"] = all_
    curves["treat_none"] = np.zeros_like(ts)
    pd.DataFrame(rows).to_csv(out / "recal_holdout.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "recal_decision_curve.csv", index=False)
    A.log("recal written")


# ----------------------------------------------------------------------- weights
def stage_weights(out, cdc_dir=Path("data/nhanes_cdc")):
    if A.DATASET != "nhanes":
        raise SystemExit("weights stage applies to NHANES only")
    w = pd.read_sas(cdc_dir / "OGTT_H.XPT", format="xport")[["SEQN", "WTSOG2YR"]]
    seqn = pd.read_csv(A.NHANES_PATH if hasattr(A, "NHANES_PATH") else "data/nhanes_2013_2014_ogtt.csv").SEQN
    weight = seqn.map(w.set_index("SEQN").WTSOG2YR)
    _, X_ho, _, y_ho = A.split()
    ho = pd.read_csv(main_dir() / "holdout_predictions.csv", index_col=0)
    oof = pd.read_csv(main_dir() / "cv_oof_predictions.csv.gz")
    rows = []
    for name, (model, rfecv) in {"stacking_rfecv": ("stacking", True), "lr": ("lr", False)}.items():
        g = oof[(oof.model == model) & (oof.rfecv == rfecv)].groupby("index").agg(y=("y", "first"), p=("proba", "mean"))
        for source, yy, pp, idx in (("development_oof", g.y.values, g.p.values, g.index),
                                    ("holdout", y_ho.values, ho.loc[X_ho.index, name].values, X_ho.index)):
            ww = weight.loc[idx].values
            ok = ww > 0
            rows.append({"model": name, "source": source, "n": len(yy), "n_positive_weight": int(ok.sum()),
                         "auc_unweighted": roc_auc_score(yy, pp), "auc_weighted": roc_auc_score(yy[ok], pp[ok], sample_weight=ww[ok]),
                         "prevalence_unweighted": yy.mean(), "prevalence_weighted": np.average(yy[ok], weights=ww[ok])})
    pd.DataFrame(rows).to_csv(out / "survey_weighted_auc.csv", index=False)
    A.log("weights written")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["nested", "ablation", "selection", "stability", "recal", "weights"], required=True)
    p.add_argument("--dataset", choices=["pima", "nhanes"], default="pima")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args(argv)
    A.DATASET = args.dataset
    out = args.output_dir or Path("results/robustness") / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    stage = args.stage
    if stage in ("nested", "ablation", "selection"):
        globals()[f"stage_{stage}"](out, args.repeats)
    else:
        globals()[f"stage_{stage}"](out)


if __name__ == "__main__":
    main()
