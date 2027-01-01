"""Regression checks for synthetic data, validation and participant separation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import eeg_ml_pipeline as engine


class Safeguards(unittest.TestCase):
    def test_combination_families_must_be_available(self):
        models = {"SVM_RBF": object(), "MLP": object()}
        with self.assertRaisesRegex(ValueError, "NoSuchModel"):
            engine._resolve_combo_options(models, ["SVM_RBF", "NoSuchModel"], None, 45)
        subset, selectors = engine._resolve_combo_options(models, ["MLP"], None, 45)
        self.assertEqual(list(subset), ["MLP"])
        self.assertEqual(selectors, list(engine._SELECTOR_KEYS))

    def test_single_predictor_combination_selectors(self):
        models = {"SVM_RBF": object()}
        _, selectors = engine._resolve_combo_options(models, None, None, 1)
        self.assertEqual(selectors, [s for s in engine._SELECTOR_KEYS if s != "rfe"])
        with self.assertRaisesRegex(ValueError, "at least two predictors"):
            engine._resolve_combo_options(models, None, ["rfe"], 1)

    def test_variance_filter_uses_unscaled_training_data(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import ParameterGrid
        rng = np.random.default_rng(42)
        X = rng.normal(size=(24, 3)) * [1, 1e-5, 0]
        y = np.arange(len(X)) % 2
        for protected in (None, [1]):
            spaces = engine.selector_spaces_from_key("var", 42, 3, protected)
            for params in ParameterGrid(spaces):
                pipe = engine.make_pipeline_template(LogisticRegression()).set_params(**params)
                pipe.fit(X, y)
                selector = pipe.named_steps["selector"]
                threshold = params.get("selector__threshold", params.get("selector__base_selector__threshold"))
                expected = [True, threshold == 0 or protected is not None, False]
                np.testing.assert_array_equal(selector.get_support(), expected)
                transformed = pipe.named_steps["post_selector_scaler"].transform(selector.transform(X))
                np.testing.assert_allclose(transformed.std(axis=0), 1.0)

    def test_headers_and_identifiers(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "fixture.csv"
            source.write_text("ID,Group,group,F\na,0,0,1\nb,1,1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                engine._read_local_table(source)
        with self.assertRaises(ValueError):
            engine._validate_features(pd.DataFrame({"SubjectID": [1, 2]}), ["SubjectID"])

    def test_row_manifest_with_repeated_participants(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = np.repeat(np.arange(18), 2)
            data = pd.DataFrame({"ID": ids, "Group": ids % 2,
                                 "EEG": np.random.default_rng(42).normal(size=len(ids))})
            source = Path(tmp) / "s.csv"
            data.to_csv(source, index=False)
            out = Path(tmp) / "out"
            engine.main([
                "--input", str(source), "--output_dir", str(out), "--metric_level", "row",
                "--outer_splits", "3", "--outer_repeats", "1", "--inner_splits", "3",
                "--n_iter", "1", "--n_boot", "0", "--models", "SVM_RBF",
                "--selector", "passthrough", "--sampler", "passthrough",
                "--fig_formats", "png", "--fig_dpi", "72", "--verbose", "0",
            ])
            manifest = pd.read_excel(next(out.rglob("outer_split_manifest.xlsx")))
            oof = pd.read_excel(next(out.rglob("oof_predictions_*.xlsx")), dtype={"unit_id": str})
            test_ids = ";".join(manifest.test_unit_ids).split(";")
            self.assertCountEqual(test_ids, oof.unit_id)
            self.assertEqual(len(set(test_ids)), len(ids))

    def test_repeated_measures(self):
        groups = np.repeat(np.arange(18), [1, 2, 3] * 6)
        y = groups % 2
        X = np.random.default_rng(3).normal(size=(len(y), 3))
        cfg = engine.CVConfig(outer_splits=3, outer_repeats=2, inner_splits=3)
        folds = engine.make_outer_splits(X, y, groups, cfg)
        self.assertEqual(len(folds), 6)
        for train, test in folds:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            inner = engine.make_inner_cv(y[train], groups[train], 4, 3)
            for a, b in inner.split(X[train], y[train], groups[train]):
                self.assertFalse(set(groups[train[a]]) & set(groups[train[b]]))
        shuffled = engine._permute_labels_with_seed(y, groups, seed=7)
        self.assertTrue(all(len(set(shuffled[groups == i])) == 1 for i in set(groups)))

    def test_sample_sd_needs_two_finite_values(self):
        import warnings
        res = {"y_unit": np.array([0, 1]), "oof_pred": np.array([0, 0]),
               "oof_score": np.array([.1, .2]), "pooled_auc": 1.0}
        for values in ([np.nan, np.nan], [0.7, np.nan], [0.7, 0.7], [0.4, 0.8]):
            valid = np.array(values)[np.isfinite(values)]
            expected = np.std(valid, ddof=1) if len(valid) >= 2 else np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                row = engine.build_evaluation_summary_row(
                    identifier_fields={}, fold_df=pd.DataFrame({"precision": values}),
                    res=res, primary_metric="roc_auc", threshold_mode="youden",
                    metric_level="row", group_score_agg="mean", n_boot=0, seed=42,
                )
                seed_summary = engine._t_based_seed_interval(values)
            np.testing.assert_allclose(row["sd_precision"], expected, equal_nan=True)
            np.testing.assert_allclose(seed_summary[1], expected, equal_nan=True)
            np.testing.assert_allclose(row["mean_precision"], valid.mean() if len(valid) else np.nan,
                                       equal_nan=True)

    def test_calibration(self):
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(engine.choose_threshold_youden(y, [.6, .7, .4, .3]), .3)
        with self.assertRaises(ValueError):
            engine.choose_threshold_youden(y, [.1, .2, .3, np.nan])

    def test_inconsistent_participant(self):
        df = pd.DataFrame({"ID": ["a", "a"], "Group": [0, 1]})
        with self.assertRaises(ValueError):
            engine._check_identifiers(df, "ID", "ID", "Group")

    def test_outcome_and_bdi(self):
        with self.assertRaises(ValueError):
            engine._coerce_labels_012(pd.Series([1.5, 0]), "Group")
        df = pd.DataFrame({"ID": ["a", "b"], "Group": [0, 1], "BDI_T": [2, 3], "EEG": [1, 4]})
        columns, _, _ = engine.build_candidate_cols(df, "ID", "Group", "ID", None, "drop")
        self.assertEqual(columns, ["EEG"])

    def test_identical_segments_keep_scores_and_intervals_fixed(self):
        rng = np.random.default_rng(19)
        y = np.arange(36) % 2
        x = rng.normal(size=(len(y), 6))
        x[:, 0] += .65 * y
        data = pd.DataFrame(x, columns=[f"MSE_{i}" for i in range(x.shape[1])])
        data.insert(0, "Group", y)
        data.insert(0, "ID", [f"S{i}" for i in range(len(y))])
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "seg.csv", Path(tmp) / "out"
            data.iloc[np.repeat(np.arange(len(data)), 2)].to_csv(source, index=False)
            engine.main([
                "--segment_input", str(source), "--output_dir", str(out),
                "--id_col", "ID", "--label_col", "Group", "--seeds", "42",
                "--segment_strategy", "random_sample", "--segment_k", "5",
                "--run_segment_robustness", "--models", "SVM_RBF",
                "--selector", "passthrough", "--sampler", "passthrough",
                "--outer_splits", "3", "--outer_repeats", "1", "--inner_splits", "3",
                "--n_iter", "2", "--n_boot", "100", "--fig_formats", "png",
                "--fig_dpi", "72", "--verbose", "0",
            ])
            draws = pd.read_excel(next(out.rglob("picked_rows.xlsx")))
            self.assertTrue((draws.groupby("group_id").orig_row_index.nunique() > 1).any())
            stats = pd.read_excel(next(out.rglob("segment_robustness_summary.xlsx")))
            self.assertEqual(len(stats), 5)
            cols = ["pooled_auc", "pooled_balanced_accuracy", "ci_auc_low", "ci_auc_high"]
            self.assertTrue(np.isfinite(stats[cols].to_numpy()).all())
            self.assertTrue((stats[cols].nunique() == 1).all())


if __name__ == "__main__":
    unittest.main()
