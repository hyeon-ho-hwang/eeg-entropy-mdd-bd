"""Exercise the production nested cross-validation engine on synthetic data."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import eeg_ml_pipeline as engine


def make_synthetic_entropy_dataset(
    n_mdd: int = 50, n_bd: int = 26, n_features: int = 45, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create synthetic band-scale entropy + CSE features and binary labels."""
    if n_features != 45:
        raise ValueError("The entropy demonstration requires 45 EEG features.")
    rng = np.random.default_rng(seed)
    n_total = n_mdd + n_bd
    y = np.array([0] * n_mdd + [1] * n_bd, dtype=int)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_total, n_features + 1))

    signal_idx = [0, 1, 4, 5, 24, 30, 35, 45]
    for j in signal_idx:
        X[y == 1, j] += 0.65

    feature_names = [f"band_scale_entropy_{i+1:02d}" for i in range(24)]
    feature_names += [f"cse_feature_{i+1:02d}" for i in range(21)]
    feature_names.append("BDI")
    return X, y, feature_names


def main(seed: int = 42) -> None:
    X, y, names = make_synthetic_entropy_dataset(seed=seed)
    cv = engine.CVConfig(outer_splits=3, outer_repeats=2, inner_splits=3, seed=seed)
    search = engine.SearchConfig(n_iter=2, random_state=seed, n_jobs=1)
    model = "SVM_RBF"
    estimator, space = engine.build_candidate_models(seed, False, "random")[model]
    selectors = engine.selector_spaces_from_key("kbest_f", seed, X.shape[1], [45])
    samplers = engine.sampler_spaces_from_key("smote", seed, 6)
    result = engine.nested_cv_evaluate(
        X=X, y=y, groups=None, feature_names=names, cfg=cv, search_cfg=search,
        pipe_template=engine.make_pipeline_template(estimator),
        param_list=engine.build_per_model_param_list(selectors, samplers, space),
        primary_metric="roc_auc", threshold_mode="youden", metric_level="row",
    )
    if not np.array_equal(result["y_unit"], y) or len(result["fold_metrics_df"]) != 6:
        raise RuntimeError("Incomplete or misaligned predictions.")
    metrics = engine.compute_binary_metrics(y, result["oof_pred"], result["oof_score"])
    print(f"Synthetic {model} benchmark with {len(y)} participants and {len(names)} predictors")
    print(f"Pooled ROC AUC = {result['pooled_auc']:.4f}")
    print(f"Pooled balanced accuracy = {metrics['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
