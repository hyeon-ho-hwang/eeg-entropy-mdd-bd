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


if __name__ == "__main__":
    unittest.main()
