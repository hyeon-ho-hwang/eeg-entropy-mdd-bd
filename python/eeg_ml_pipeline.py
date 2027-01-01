#!/usr/bin/env python3
"""Leakage-controlled nested cross-validation pipeline for EEG entropy features.

Supports subject-level and segment-level tabular inputs (Excel/CSV) across binary
diagnostic contrasts (MDD vs. BD spectrum, MDD vs. converted BD, MDD vs. diagnosed BD),
with training-fold-only imputation, standardization, feature selection, class-imbalance
resampling, Youden J threshold calibration, bootstrap confidence intervals, permutation
testing, feature-family ablation, and optional SHAP interpretability.

Usage
-----
  python python/eeg_ml_pipeline.py \
    --input data/subject_features.xlsx --sheet Sheet1 --run_all_tasks \
    --run_bdi_compare --run_ablation --run_permutation \
    --primary_metric roc_auc --threshold_mode youden \
    --seeds 42,123,2026 --output_dir outputs_primary
"""

from __future__ import annotations

import os
import sys
import tempfile

# Configure a writable Matplotlib cache directory prior to importing matplotlib.
if "MPLCONFIGDIR" not in os.environ:
    uid = str(os.getuid()) if hasattr(os, "getuid") else "na"
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), f"mplconfig_{uid}")
try:
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    if not os.access(os.environ["MPLCONFIGDIR"], os.W_OK):
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_")
except Exception:
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_")

import argparse
import json
import math
import random
import re
import warnings
from dataclasses import dataclass, asdict, is_dataclass
from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple

from joblib import Parallel, delayed

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    ParameterSampler,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE, VarianceThreshold
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE, SVMSMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    _HAS_BRF = True
except Exception:
    BalancedRandomForestClassifier = None
    _HAS_BRF = False

try:
    from sklearn.model_selection import StratifiedGroupKFold
    _HAS_SGKF = True
except Exception:
    _HAS_SGKF = False
    StratifiedGroupKFold = None

try:
    from scipy.stats import loguniform, t as student_t
    _HAS_LOGUNIFORM = True
    _HAS_STUDENT_T = True
except Exception:
    loguniform = None
    student_t = None
    _HAS_LOGUNIFORM = False
    _HAS_STUDENT_T = False

try:
    import shap
    _HAS_SHAP = True
except Exception:
    shap = None
    _HAS_SHAP = False

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    XGBClassifier = None
    _HAS_XGB = False


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _find_all_files(root_dir: str, filename: str) -> List[str]:
    hits: List[str] = []
    for r, _, files in os.walk(root_dir):
        if filename in files:
            hits.append(os.path.join(r, filename))
    return hits


def json_sanitize(obj: Any) -> Any:
    """Make objects JSON serializable without losing key info."""
    if is_dataclass(obj):
        return {str(k): json_sanitize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        return json_sanitize(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    return str(obj)


def save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_sanitize(obj), f, indent=2, ensure_ascii=False, allow_nan=False)


def save_dataframe_outputs(df: pd.DataFrame, out_dir: str, stem: str, index: bool = False) -> None:
    """Save a tabular DataFrame as an Excel (.xlsx) workbook."""
    ensure_dir(out_dir)
    xlsx_path = os.path.join(out_dir, f"{stem}.xlsx")
    try:
        _excel_safe(df).to_excel(xlsx_path, index=index)
    except Exception as e:
        raise RuntimeError(f"Failed to export Excel file '{xlsx_path}': {e}") from e


def save_dataframe_xlsx(df: pd.DataFrame, path: str, index: bool = False) -> None:
    """Save a single table to an .xlsx path."""
    path = str(path)
    if not path.lower().endswith(".xlsx"):
        raise ValueError(f"Output table path must end with .xlsx: {path}")
    out_dir = os.path.dirname(path)
    if out_dir:
        ensure_dir(out_dir)
    try:
        _excel_safe(df).to_excel(path, index=index)
    except Exception as e:
        raise RuntimeError(f"Failed to export Excel file '{path}': {e}") from e


def env_versions() -> Dict[str, str]:
    import sklearn
    import imblearn
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "imblearn": imblearn.__version__,
        "matplotlib": matplotlib.__version__,
        "scipy": (__import__("scipy").__version__ if _HAS_LOGUNIFORM else "not_installed"),
        "xgboost": (getattr(__import__("xgboost"), "__version__", "NA") if _HAS_XGB else "not_installed"),
        "balanced_random_forest": ("available" if _HAS_BRF else "not_installed"),
        "shap": (getattr(__import__("shap"), "__version__", "NA") if _HAS_SHAP else "not_installed"),
    }


def set_global_seed(seed: int) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


class _Tee:
    """Duplicate writes to a primary stream and a log file."""
    def __init__(self, primary, logfile):
        self.primary = primary
        self.logfile = logfile

    def write(self, msg):
        try:
            self.primary.write(msg)
        except Exception:
            pass
        try:
            self.logfile.write(msg)
        except Exception:
            pass

    def flush(self):
        try:
            self.primary.flush()
        except Exception:
            pass
        try:
            self.logfile.flush()
        except Exception:
            pass


@dataclass(frozen=True)
class FigConfig:
    formats: Tuple[str, ...] = ("tiff",)
    dpi: int = 600
    font_family: str = "Times New Roman"
    font_size: int = 10
    transparent: bool = False


def configure_matplotlib(fig_cfg: FigConfig) -> None:
    try:
        matplotlib.set_loglevel("error")
    except Exception:
        pass
    try:
        import logging
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    except Exception:
        pass

    matplotlib.rcParams.update(
        {
            "font.family": fig_cfg.font_family,
            "font.size": fig_cfg.font_size,
            "axes.labelsize": fig_cfg.font_size,
            "axes.titlesize": fig_cfg.font_size,
            "legend.fontsize": max(8, fig_cfg.font_size - 2),
            "xtick.labelsize": max(8, fig_cfg.font_size - 2),
            "ytick.labelsize": max(8, fig_cfg.font_size - 2),
        }
    )

    try:
        from matplotlib import font_manager
        names = {f.name for f in font_manager.fontManager.ttflist}
        if fig_cfg.font_family not in names:
            warnings.warn(
                f"[Figure] Font '{fig_cfg.font_family}' not installed. Matplotlib will fall back to an available font."
            )
    except Exception:
        pass


def _normalize_fig_formats(fmt_str: str) -> Tuple[str, ...]:
    fmts = []
    for x in str(fmt_str).split(","):
        x = x.strip().lower()
        if not x:
            continue
        if x.startswith("."):
            x = x[1:]
        fmts.append(x)
    return tuple(fmts) if fmts else ("tiff",)


def save_figure(fig: plt.Figure, base_path_no_ext: str, fig_cfg: FigConfig) -> None:
    out_dir = os.path.dirname(base_path_no_ext)
    if out_dir:
        ensure_dir(out_dir)
    for fmt in fig_cfg.formats:
        path = f"{base_path_no_ext}.{fmt}"
        fig.savefig(path, dpi=fig_cfg.dpi, bbox_inches="tight", transparent=fig_cfg.transparent)


_TASK_DISPLAY_NAMES = {
    "mdd_vs_bd_spectrum": "MDD vs. BD Spectrum",
    "mdd_vs_spectrum": "MDD vs. BD Spectrum",
    "mdd_vs_converted": "MDD vs. Converted BD",
    "mdd_vs_diagnosed": "MDD vs. Diagnosed BD",
}

_BDI_DISPLAY_NAMES = {
    "drop": "EEG Features Only",
    "include": "EEG Features + BDI",
    "bdi_only": "BDI Only",
}

_SEGMENT_DISPLAY_NAMES = {
    "none": "All Segments",
    "aggregate_mean": "Subject-Level Mean Aggregation",
    "aggregate_median": "Subject-Level Median Aggregation",
    "random_sample": "One Random Segment per Subject",
}

_METRIC_LEVEL_DISPLAY_NAMES = {
    "row": "Observation-Level Evaluation",
    "group": "Subject-Level Evaluation",
}

_MODEL_DISPLAY_NAMES = {
    "SVM_RBF": "Support Vector Machine (RBF)",
    "SVM_LinearSVC": "Support Vector Machine (Linear)",
    "LogReg_L1L2": "Logistic Regression (L1/L2)",
    "RidgeClassifier": "Ridge Classifier",
    "LDA": "Linear Discriminant Analysis",
    "LDA_Shrinkage": "Shrinkage Linear Discriminant Analysis",
    "QDA": "Quadratic Discriminant Analysis",
    "RandomForest": "Random Forest",
    "BalancedRandomForest": "Balanced Random Forest",
    "GradientBoosting": "Gradient Boosting",
    "MLP": "Multilayer Perceptron",
    "XGBoost": "Extreme Gradient Boosting",
}


def _display_name(mapping: Dict[str, str], key: str) -> str:
    key = str(key).strip()
    return mapping.get(key, key.replace("_", " ").strip())


def make_condition_display_name(
    *,
    bdi_mode: str,
    segment_strategy: str,
    metric_level: str,
    has_multi_rows: bool,
) -> str:
    parts = [_display_name(_BDI_DISPLAY_NAMES, bdi_mode)]
    seg_key = str(segment_strategy).lower().strip()

    if has_multi_rows:
        parts.append(_display_name(_SEGMENT_DISPLAY_NAMES, seg_key))
        if seg_key == "none":
            parts.append(_display_name(_METRIC_LEVEL_DISPLAY_NAMES, str(metric_level).lower().strip()))

    return "; ".join([p for p in parts if str(p).strip()])


def make_roc_title(
    *,
    model_name: str,
    task: str,
    bdi_mode: str,
    segment_strategy: str,
    metric_level: str,
    has_multi_rows: bool,
) -> str:
    model_txt = _display_name(_MODEL_DISPLAY_NAMES, model_name)
    task_txt = _display_name(_TASK_DISPLAY_NAMES, str(task).lower().strip())
    cond_txt = make_condition_display_name(
        bdi_mode=bdi_mode,
        segment_strategy=segment_strategy,
        metric_level=metric_level,
        has_multi_rows=has_multi_rows,
    )
    return f"ROC Curve for {model_txt}: {task_txt} ({cond_txt})"


def plot_roc(y_true: np.ndarray, y_score: np.ndarray, title: str) -> plt.Figure:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    except Exception as e:
        ax.text(0.5, 0.5, f"ROC unavailable: {e}", ha="center", va="center")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    return fig


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], title: str) -> plt.Figure:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    im = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True",
        xlabel="Predicted",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    return fig


def export_confusion_outputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    out_dir: str,
    model_name: str,
    fig_cfg: FigConfig,
) -> None:
    ensure_dir(out_dir)
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    save_dataframe_xlsx(cm_df, os.path.join(out_dir, f"confusion_{model_name}.xlsx"), index=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        cmn = cm / cm.sum(axis=1, keepdims=True)
    cmn = np.nan_to_num(cmn, nan=0.0)
    cmn_df = pd.DataFrame(cmn, index=labels, columns=labels)
    save_dataframe_xlsx(cmn_df, os.path.join(out_dir, f"confusion_{model_name}_normalized.xlsx"), index=True)

    fig = save_confusion_matrix(y_true, y_pred, labels=labels, title=f"{model_name} Confusion")
    save_figure(fig, os.path.join(out_dir, f"confusion_{model_name}"), fig_cfg)
    plt.close(fig)


def _excel_safe(frame):
    def escape(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    result = frame.copy()
    for column in result.select_dtypes(include=["object", "string"]).columns:
        result[column] = result[column].map(escape)
    result.columns = result.columns.map(escape)
    return result


def _read_local_table(path, sheet=None):
    """Reject ambiguous headers before pandas can rename repeated columns."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ValueError("A local CSV or Excel file is required.")
    if path.lower().endswith((".xlsx", ".xls")):
        reader = pd.read_excel
        opts = {"sheet_name": sheet if sheet is not None else 0}
    elif path.lower().endswith(".csv"):
        reader = pd.read_csv
        opts = {}
    else:
        raise ValueError("Supported formats are CSV, XLSX and XLS.")
    header = reader(path, **opts, header=None, nrows=1, keep_default_na=False).iloc[0]
    names = [str(value).strip() for value in header]
    if (any(not name or name.startswith(("=", "+", "-", "@")) for name in names)
            or len({name.casefold() for name in names}) != len(names)):
        raise ValueError("Use unique, nonempty plain-text column names.")
    frame = reader(path, **opts, dtype=object)
    if frame.empty or frame.shape[1] != len(names) or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Empty table or inconsistent column count.")
    frame.columns = names
    return frame


def _validate_features(frame, names):
    metadata = {"id", "group", "label", "target", "class", "subject", "subjectid",
                "participantid", "patientid", "diagnosis", "outcome", "filename",
                "recordid", "sessionid", "segmentid", "index", "patient", "name", "email"}
    for name in names:
        key = "".join(c for c in str(name).casefold() if c.isalnum())
        if key in metadata or key.startswith("unnamed"):
            raise ValueError("Possible identifier or outcome in features. Select predictors explicitly.")
    numeric = frame[names].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if not names or np.isinf(values).any() or np.isnan(values).all(axis=0).any():
        raise ValueError("Predictors must be numeric with no infinite or entirely missing columns.")
    return numeric


def _check_identifiers(frame, id_col, group_col, label_col):
    if not group_col or label_col in (group_col, id_col):
        raise ValueError("Specify a participant key distinct from the outcome.")
    for key in {id_col, group_col} - {None}:
        if frame[key].isna().any():
            raise ValueError("Missing participant or group key.")
        frame[key] = frame[key].astype(str).str.strip()
        if frame[key].str.casefold().nunique() != frame[key].nunique():
            raise ValueError("Participant codes must not differ only by letter case.")
        if frame[key].eq("").any():
            raise ValueError("Empty participant or group key.")
    if id_col and (frame.groupby(id_col)[group_col].nunique() != 1).any():
        raise ValueError("A participant belongs to multiple cross-validation groups.")
    if frame[label_col].isna().any() or (frame.groupby(group_col)[label_col].nunique() != 1).any():
        raise ValueError("Missing or inconsistent outcome within a group.")
    # Use sequential run-local codes in exported split manifests and predictions.
    for key in {id_col, group_col} - {None}:
        codes, _ = pd.factorize(frame[key], sort=False)
        frame[key] = [f"unit_{code + 1}" for code in codes]


def read_table(path: str, sheet: Optional[str] = None) -> pd.DataFrame:
    return _read_local_table(path, sheet)


def parse_col_spec(spec: str, df: pd.DataFrame) -> str:
    """Parse column spec: integer index as string or exact column name (case-insensitive)."""
    s = str(spec).strip()
    if s.isdigit():
        idx = int(s)
        if idx < 0 or idx >= df.shape[1]:
            raise ValueError(f"Column index out of range: {idx}")
        return str(df.columns[idx])

    cols = list(df.columns.astype(str))
    lower_map = {c.lower(): c for c in cols}
    if s.lower() in lower_map:
        return lower_map[s.lower()]

    raise ValueError(f"Column not found: {spec}")


def _autodetect_bdi_col(df: pd.DataFrame) -> Optional[str]:
    matches = [str(c) for c in df.columns if re.match(r"(?i)^bdi(?:$|[_ -]|ii|2|total)", str(c))]
    if len(matches) > 1:
        raise ValueError("Ambiguous BDI columns. Supply a single baseline score.")
    return matches[0] if matches else None


def select_cols_by_regex(cols: Sequence[str], pattern: Optional[str]) -> List[str]:
    if pattern is None or str(pattern).strip() == "":
        return list(cols)
    rx = re.compile(pattern)
    return [c for c in cols if rx.search(str(c))]


def _coerce_labels_012(series: pd.Series, label_col: str) -> np.ndarray:
    """Coerce labels robustly to {0,1,2}."""
    y_num = pd.to_numeric(series, errors="coerce")
    if not y_num.isin([0, 1, 2]).all():
        raise ValueError(f"Column {label_col!r} requires exact 0, 1 or 2 labels.")
    return y_num.to_numpy(dtype=int)


def build_binary_task(df: pd.DataFrame, label_col: str, task: str) -> Tuple[pd.DataFrame, List[str]]:
    task = str(task).lower().strip()
    task_map = {
        "mdd_vs_bd_spectrum": "mdd_vs_bd_spectrum",
        "mdd_vs_spectrum": "mdd_vs_bd_spectrum",
        "mdd_vs_converted": "mdd_vs_converted",
        "mdd_vs_diagnosed": "mdd_vs_diagnosed",
    }
    if task not in task_map:
        raise ValueError(
            f"Unknown task: {task}. Use one of: mdd_vs_bd_spectrum, mdd_vs_converted, mdd_vs_diagnosed."
        )
    canonical = task_map[task]

    df = df.copy()
    y0 = _coerce_labels_012(df[label_col], label_col=label_col)
    keep = np.isin(y0, [0, 1, 2])

    if canonical == "mdd_vs_bd_spectrum":
        y_bin = (y0 != 0).astype(int)
        class_names = ["MDD(0)", "BD_spectrum(1/2)"]
    elif canonical == "mdd_vs_converted":
        keep = np.isin(y0, [0, 1])
        y_bin = (y0 == 1).astype(int)
        class_names = ["MDD(0)", "Converted_BD(1)"]
    else:
        keep = np.isin(y0, [0, 2])
        y_bin = (y0 == 2).astype(int)
        class_names = ["MDD(0)", "Diagnosed_BD(2)"]

    df = df.loc[keep].copy()
    df[label_col] = y_bin[keep]
    return df, class_names


def aggregate_by_group(df: pd.DataFrame, group_col: str, label_col: str, method: str) -> pd.DataFrame:
    method = str(method).lower().strip()
    if method not in {"median", "mean"}:
        raise ValueError("method must be 'median' or 'mean'")
    out = []
    for gid, gdf in df.groupby(group_col, sort=False):
        labs = gdf[label_col].unique()
        if labs.size != 1:
            raise ValueError(f"Group {gid} has multiple labels: {labs}")
        row = {group_col: gid, label_col: int(labs[0])}
        for col in gdf.columns:
            if col in {group_col, label_col}:
                continue
            v = pd.to_numeric(gdf[col], errors="coerce").values
            row[col] = float(np.nanmedian(v)) if method == "median" else float(np.nanmean(v))
        out.append(row)
    return pd.DataFrame(out)


def sample_one_row_per_group(df: pd.DataFrame, group_col: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    idx = []
    for _, gdf in df.groupby(group_col, sort=False):
        idx.append(int(rng.choice(gdf.index.values)))
    return df.loc[idx].copy()


def build_candidate_cols(
    df: pd.DataFrame,
    id_col: str,
    label_col: str,
    group_col: str,
    bdi_col: Optional[str],
    bdi_mode: str,
    feature_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
) -> Tuple[List[str], Optional[List[int]], Optional[str]]:
    """
    bdi_mode:
      - drop: EEG-only
      - include: EEG+BDI (BDI protected from selectors)
      - bdi_only: BDI only
    """
    bdi_mode = str(bdi_mode).lower().strip()
    if bdi_mode not in {"drop", "include", "bdi_only"}:
        raise ValueError("bdi_mode must be drop/include/bdi_only")

    detected_bdi = _autodetect_bdi_col(df)
    if bdi_col and detected_bdi and bdi_col != detected_bdi:
        raise ValueError("Conflicting BDI columns.")
    bdi_col_resolved = bdi_col if bdi_col is not None else detected_bdi

    cols = [str(c) for c in df.columns if str(c) not in {id_col, label_col, group_col}]
    cols = select_cols_by_regex(cols, feature_regex)
    if exclude_regex:
        rx = re.compile(exclude_regex)
        cols = [c for c in cols if not rx.search(c)]

    if bdi_col_resolved is not None and bdi_col_resolved in {id_col, label_col, group_col}:
        raise ValueError("The BDI predictor must be distinct from identifiers and labels.")
    protected: Optional[List[int]] = None

    if bdi_mode == "bdi_only":
        if bdi_col_resolved is None or bdi_col_resolved not in df.columns:
            raise ValueError("BDI column not found for bdi_only")
        cols = [str(bdi_col_resolved)]
        protected = [0]
    elif bdi_mode == "drop":
        if bdi_col_resolved is not None and str(bdi_col_resolved) in cols:
            cols = [c for c in cols if c != str(bdi_col_resolved)]
        protected = None
    else:
        if bdi_col_resolved is None or bdi_col_resolved not in df.columns:
            raise ValueError("BDI column not found for include")
        if str(bdi_col_resolved) not in cols:
            cols = cols + [str(bdi_col_resolved)]
        protected = [cols.index(str(bdi_col_resolved))]

    if not cols:
        raise ValueError("No feature columns selected. Check regex/bdi_mode.")
    return cols, protected, bdi_col_resolved


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop features with abs(corr)>threshold (greedy)."""
    def __init__(self, threshold: float = 0.95, method: str = "pearson"):
        self.threshold = float(threshold)
        self.method = str(method)
        self.support_mask_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        n = X.shape[1]
        if n <= 1:
            self.support_mask_ = np.ones(n, dtype=bool)
            return self
        df = pd.DataFrame(X)
        corr = df.corr(method=self.method).values
        corr = np.nan_to_num(corr, nan=0.0)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            if not keep[i]:
                continue
            for j in range(i + 1, n):
                if keep[j] and abs(corr[i, j]) > self.threshold:
                    keep[j] = False
        self.support_mask_ = keep
        return self

    def transform(self, X):
        if self.support_mask_ is None:
            raise RuntimeError("CorrelationFilter not fit")
        X = np.asarray(X)
        return X[:, self.support_mask_]

    def get_support(self, indices: bool = False):
        if self.support_mask_ is None:
            raise RuntimeError("CorrelationFilter not fit")
        if indices:
            return np.where(self.support_mask_)[0]
        return self.support_mask_


class CovariateProtector(BaseEstimator, TransformerMixin):
    """Ensure protected feature indices are always retained (e.g., BDI in EEG+BDI)."""
    def __init__(self, base_selector: Any, protected_indices: Optional[List[int]] = None):
        self.base_selector = base_selector
        self.protected_indices = protected_indices
        self.support_mask_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        n = X.shape[1]
        bs = clone(self.base_selector)
        bs.fit(X, y)
        self.base_selector_ = bs

        if hasattr(bs, "get_support"):
            base_mask = np.asarray(bs.get_support(), dtype=bool)
            if base_mask.shape[0] != n:
                raise ValueError("Base selector support length mismatch")
        else:
            base_mask = np.ones(n, dtype=bool)

        prot = np.zeros(n, dtype=bool)
        for idx in self.protected_indices or []:
            if not 0 <= int(idx) < n:
                raise ValueError("Invalid protected feature index.")
            prot[int(idx)] = True
        self.support_mask_ = np.logical_or(base_mask, prot)
        return self

    def transform(self, X):
        if self.support_mask_ is None:
            raise RuntimeError("CovariateProtector not fit")
        X = np.asarray(X)
        return X[:, self.support_mask_]

    def get_support(self, indices: bool = False):
        if self.support_mask_ is None:
            raise RuntimeError("CovariateProtector not fit")
        if indices:
            return np.where(self.support_mask_)[0]
        return self.support_mask_


@dataclass(frozen=True)
class CVConfig:
    outer_splits: int = 5
    outer_repeats: int = 2
    inner_splits: int = 4
    seed: int = 42


@dataclass(frozen=True)
class SearchConfig:
    method: str = "random"
    n_iter: int = 30
    n_jobs: int = 1
    random_state: int = 42
    error_score: float = np.nan


def _logspace_list(lo: float, hi: float, n: int) -> List[float]:
    lo = float(lo); hi = float(hi); n = int(n)
    if n <= 1:
        return [lo]
    return [float(x) for x in np.logspace(math.log10(lo), math.log10(hi), n)]


def build_candidate_models(seed: int, enable_xgboost: bool, search_method: str) -> Dict[str, Tuple[Any, Any]]:
    seed = int(seed)
    sm = str(search_method).lower().strip()
    continuous = (sm != "grid") and _HAS_LOGUNIFORM

    models: Dict[str, Tuple[Any, Any]] = {}

    models["SVM_RBF"] = (
        SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=seed),
        {
            "clf__C": (loguniform(1e-3, 1e3) if continuous else _logspace_list(1e-3, 1e3, 13)),
            "clf__gamma": (loguniform(1e-4, 1e1) if continuous else list(np.unique(np.concatenate([np.logspace(-4, 0, 13), np.logspace(0, 1, 4)])))),
        },
    )

    models["SVM_LinearSVC"] = (
        LinearSVC(class_weight="balanced", random_state=seed, max_iter=20000),
        {"clf__C": (loguniform(1e-4, 1e2) if continuous else _logspace_list(1e-4, 1e2, 12))},
    )

    models["LogReg_L1L2"] = (
        LogisticRegression(class_weight="balanced", solver="saga", max_iter=20000, random_state=seed),
        {
            "clf__l1_ratio": [1.0, 0.0],
            "clf__C": (loguniform(1e-4, 1e3) if continuous else _logspace_list(1e-4, 1e3, 14)),
        },
    )

    models["RidgeClassifier"] = (
        RidgeClassifier(class_weight="balanced", random_state=seed),
        {
            "clf__alpha": (loguniform(1e-3, 1e3) if continuous else _logspace_list(1e-3, 1e3, 13)),
            "clf__solver": ["auto", "svd", "lsqr", "sag", "saga"],
        },
    )

    models["LDA"] = (LinearDiscriminantAnalysis(), {})

    models["LDA_Shrinkage"] = (
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        {},
    )

    models["QDA"] = (QuadraticDiscriminantAnalysis(), {"clf__reg_param": np.linspace(0.0, 0.5, 6).tolist()})

    models["RandomForest"] = (
        RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=1
        ),
        {
            "clf__n_estimators": [200, 500, 800],
            "clf__max_depth": [None, 3, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2", None],
        },
    )

    if _HAS_BRF:
        models["BalancedRandomForest"] = (
            BalancedRandomForestClassifier(
                n_estimators=500,
                random_state=seed,
                n_jobs=1,
            ),
            {
                "clf__n_estimators": [200, 500, 800],
                "clf__max_depth": [None, 3, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2", None],
            },
        )

    models["GradientBoosting"] = (
        GradientBoostingClassifier(random_state=seed),
        {
            "clf__n_estimators": [100, 300, 500],
            "clf__learning_rate": [0.01, 0.05, 0.1],
            "clf__max_depth": [1, 2, 3],
            "clf__subsample": [0.7, 0.9, 1.0],
        },
    )

    models["MLP"] = (
        MLPClassifier(
            random_state=seed,
            max_iter=4000,
            early_stopping=False,
            n_iter_no_change=30,
        ),
        {
            "clf__hidden_layer_sizes": [(20,), (50,), (50, 20)],
            "clf__alpha": (_logspace_list(1e-5, 1e-1, 7)),
            "clf__learning_rate_init": (_logspace_list(1e-4, 1e-2, 6)),
        },
    )

    if enable_xgboost and _HAS_XGB:
        models["XGBoost"] = (
            XGBClassifier(
                random_state=seed,
                n_estimators=400,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                eval_metric="logloss",
                n_jobs=1,
                verbosity=0,
            ),
            {
                "clf__n_estimators": [200, 400, 600],
                "clf__max_depth": [2, 3, 4],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.7, 0.9, 1.0],
                "clf__reg_lambda": [0.0, 1.0, 5.0, 10.0],
            },
        )

    return models


_DEFAULT_K_LIST = [5, 10, 15, 20, "all"]
_DEFAULT_CORR_LIST = [0.90, 0.93, 0.95, 0.97]
_DEFAULT_VAR_LIST = [0.0, 1e-6, 1e-5, 1e-4]

_SELECTOR_KEYS = ["passthrough", "var", "corr", "kbest_f", "kbest_mi", "rfe"]
_SAMPLER_KEYS = ["passthrough", "over", "under", "smote", "borderline_smote", "svmsmote", "adasyn"]


def _safe_k_list(n_features: int) -> List[Any]:
    n_features = int(n_features)
    if n_features <= 0:
        return ["all"]
    out: List[Any] = []
    for k in _DEFAULT_K_LIST:
        if k == "all":
            out.append("all")
        else:
            if int(k) <= n_features:
                out.append(int(k))
    return out if out else ["all"]


def _safe_rfe_n_list(n_features: int) -> List[int]:
    n_features = int(n_features)
    base = [5, 10, 15, 20]
    out = [n for n in base if n <= n_features]
    if not out:
        out = [max(1, min(n_features, 5))]
    return out


def build_selector_spaces(seed: int, n_features: int, protected_indices: Optional[List[int]]) -> List[Dict[str, Any]]:
    keys = ("passthrough", "kbest_f", "rfe") if n_features > 1 else ("passthrough",)
    return [space for key in keys for space in selector_spaces_from_key(key, seed, n_features, protected_indices)]


def selector_spaces_from_key(key: str, seed: int, n_features: int, protected_indices: Optional[List[int]]) -> List[Dict[str, Any]]:
    from functools import partial
    key = str(key).lower().strip()
    if key not in _SELECTOR_KEYS:
        raise ValueError(f"Unknown selector key: {key}")
    prot = protected_indices if protected_indices is not None else None
    k_list = _safe_k_list(n_features)
    rfe_n_list = _safe_rfe_n_list(n_features)
    mi = partial(mutual_info_classif, random_state=int(seed))

    base_lr = LogisticRegression(
        solver="liblinear",
        class_weight="balanced",
        random_state=int(seed),
        max_iter=20000,
    )

    if key == "passthrough":
        return [{"selector": ["passthrough"]}]
    if key == "var":
        # Apply the threshold in imputed feature units, then scale selected columns.
        sel: Any = VarianceThreshold()
        threshold_key = "selector__threshold"
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            threshold_key = "selector__base_selector__threshold"
        return [{"scaler": ["passthrough"], "selector": [sel],
                 threshold_key: _DEFAULT_VAR_LIST, "post_selector_scaler": [StandardScaler()]}]
    if key == "corr":
        sel = CorrelationFilter()
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            return [{"selector": [sel], "selector__base_selector__threshold": _DEFAULT_CORR_LIST}]
        return [{"selector": [sel], "selector__threshold": _DEFAULT_CORR_LIST}]
    if key == "kbest_f":
        sel = SelectKBest(score_func=f_classif)
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            return [{"selector": [sel], "selector__base_selector__k": k_list}]
        return [{"selector": [sel], "selector__k": k_list}]
    if key == "kbest_mi":
        sel = SelectKBest(score_func=mi)
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            return [{"selector": [sel], "selector__base_selector__k": k_list}]
        return [{"selector": [sel], "selector__k": k_list}]

    sel = RFE(estimator=base_lr, step=0.1)
    if prot is not None:
        sel = CovariateProtector(sel, prot)
        return [{"selector": [sel], "selector__base_selector__n_features_to_select": rfe_n_list}]
    return [{"selector": [sel], "selector__n_features_to_select": rfe_n_list}]


def build_sampler_spaces(seed: int, min_minority_size: int) -> List[Dict[str, Any]]:
    keys = ("passthrough", "smote", "borderline_smote") if min_minority_size >= 2 else ("passthrough",)
    return [space for key in keys for space in sampler_spaces_from_key(key, seed, min_minority_size)]


def sampler_spaces_from_key(key: str, seed: int, min_minority_size: int) -> List[Dict[str, Any]]:
    key = str(key).lower().strip()
    if key not in _SAMPLER_KEYS:
        raise ValueError(f"Unknown sampler key: {key}")
    seed = int(seed)
    min_minority_size = int(min_minority_size)

    if key == "passthrough":
        return [{"sampler": ["passthrough"]}]
    if key == "over":
        return [{"sampler": [RandomOverSampler(random_state=seed)]}]
    if key == "under":
        return [{"sampler": [RandomUnderSampler(random_state=seed)]}]

    k_max = min_minority_size - 1
    if k_max < 1:
        raise ValueError("Insufficient minority observations for this sampler.")
    base_k = [1, 2, 3, 5, 7]
    k_list = [k for k in base_k if k <= k_max] or [k_max]

    if key == "smote":
        return [{"sampler": [SMOTE(random_state=seed)], "sampler__k_neighbors": k_list}]
    if key == "borderline_smote":
        return [{"sampler": [BorderlineSMOTE(random_state=seed, m_neighbors=min(10, k_max))], "sampler__k_neighbors": k_list}]
    if key == "svmsmote":
        return [{"sampler": [SVMSMOTE(random_state=seed, m_neighbors=min(10, k_max))], "sampler__k_neighbors": k_list}]
    return [{"sampler": [ADASYN(random_state=seed)], "sampler__n_neighbors": k_list}]


def build_per_model_param_list(
    selector_spaces: List[Dict[str, Any]],
    sampler_spaces: List[Dict[str, Any]],
    model_space: Any,
) -> List[Dict[str, Any]]:
    model_spaces = model_space if isinstance(model_space, list) else [model_space]
    plist: List[Dict[str, Any]] = []
    for ssel, ssam, smod in product(selector_spaces, sampler_spaces, model_spaces):
        d: Dict[str, Any] = {}
        d.update(ssel); d.update(ssam); d.update(smod)
        plist.append(d)
    return plist


def build_search(pipe: Any, search_cfg: SearchConfig, param_list: List[Dict[str, Any]], inner_cv: Any, scoring: str):
    method = str(search_cfg.method).lower().strip()
    if method == "grid":
        return GridSearchCV(
            estimator=pipe,
            param_grid=param_list,
            scoring=scoring,
            refit=True,
            cv=inner_cv,
            n_jobs=search_cfg.n_jobs,
            error_score=search_cfg.error_score,
        )
    return RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_list,
        n_iter=int(search_cfg.n_iter),
        scoring=scoring,
        refit=True,
        cv=inner_cv,
        n_jobs=search_cfg.n_jobs,
        random_state=int(search_cfg.random_state),
        error_score=search_cfg.error_score,
    )


def _search_uses_manual_cv(
    *,
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    groups: Optional[np.ndarray],
) -> bool:
    scorer = get_scorer_name(primary_metric)
    metric_level = str(metric_level).lower().strip()
    return bool(
        (_is_group_aware(groups) and metric_level == "group")
        or (scorer == "balanced_accuracy" and str(threshold_mode).lower().strip() == "youden")
    )


def _candidate_param_iter(param_list: List[Dict[str, Any]], search_cfg: SearchConfig) -> List[Dict[str, Any]]:
    method = str(search_cfg.method).lower().strip()
    if method == "grid":
        return [dict(p) for p in ParameterGrid(param_list)]
    return [dict(p) for p in ParameterSampler(param_list, n_iter=int(search_cfg.n_iter), random_state=int(search_cfg.random_state))]


def _max_feasible_splits(y: np.ndarray, groups: Optional[np.ndarray]) -> int:
    y_ref = _split_reference_labels(y, groups)
    n0_ref, n1_ref = _class_counts_binary(y_ref)
    return int(min(n0_ref, n1_ref))


def make_adaptive_inner_cv(y: np.ndarray, groups: Optional[np.ndarray], seed: int, requested_splits: int):
    max_splits = _max_feasible_splits(y, groups)
    eff = min(int(requested_splits), int(max_splits))
    if eff < 2:
        raise ValueError("Insufficient independent participants for inner cross-validation.")
    return make_inner_cv(y, groups, seed=seed, n_splits=int(eff))


def _score_search_fold(
    *,
    y_true: np.ndarray,
    y_score_rows: np.ndarray,
    groups_val: Optional[np.ndarray],
    metric_level: str,
    primary_metric: str,
    threshold_mode: str,
    threshold: float,
    group_score_agg: str,
) -> float:
    scorer = get_scorer_name(primary_metric)
    metric_level = str(metric_level).lower().strip()
    threshold_mode = str(threshold_mode).lower().strip()

    if metric_level == "group" and groups_val is not None and _is_group_aware(groups_val):
        eval_val = _prepare_eval_units(y_true, groups_val, metric_level="group")
        y_eval = eval_val["unit_y"]
        unit_ids = eval_val["unit_ids"]
        row_to_unit = eval_val["row_to_unit"]
        y_score_eval = _aggregate_scores_by_unit(y_score_rows, row_to_unit, unit_ids, agg=group_score_agg)
    else:
        y_eval = np.asarray(y_true).astype(int).reshape(-1)
        y_score_eval = np.asarray(y_score_rows).astype(float).reshape(-1)

    if scorer == "roc_auc":
        if np.unique(y_eval).size < 2:
            return float("nan")
        try:
            return float(roc_auc_score(y_eval, y_score_eval))
        except Exception:
            return float("nan")

    thr = float(threshold) if threshold_mode == "youden" else 0.5
    y_pred_eval = (np.asarray(y_score_eval, dtype=float) >= thr).astype(int)
    return float(compute_binary_metrics(y_eval, y_pred_eval, y_score_eval).get("balanced_accuracy", float("nan")))


def _resolved_n_jobs(n_jobs: int, n_tasks: Optional[int] = None) -> int:
    try:
        n = int(n_jobs)
    except Exception:
        n = 1
    if n == 0:
        n = 1
    if n < 0:
        n = os.cpu_count() or 1
    n = max(1, n)
    if n_tasks is not None:
        n = min(n, max(1, int(n_tasks)))
    return n


def _outer_parallel_inner_n_jobs(requested_n_jobs: int, n_tasks: int) -> Tuple[int, int]:
    workers = _resolved_n_jobs(requested_n_jobs, n_tasks=n_tasks)
    inner_n_jobs = 1 if workers > 1 else int(requested_n_jobs)
    if inner_n_jobs == 0:
        inner_n_jobs = 1
    return workers, inner_n_jobs


def _t_based_seed_interval(values: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float, float, int]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0

    mean_v = float(np.mean(vals))
    sd_v = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
    if n < 2:
        return mean_v, sd_v, float("nan"), float("nan"), n

    if _HAS_STUDENT_T and student_t is not None:
        t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
    else:
        t_crit = 1.959963984540054
    half_width = t_crit * sd_v / math.sqrt(float(n))
    return mean_v, sd_v, mean_v - half_width, mean_v + half_width, n


def _evaluate_manual_search_candidate(
    *,
    cand_idx: int,
    params: Dict[str, Any],
    pipe_template: Any,
    split_indices: List[Tuple[np.ndarray, np.ndarray]],
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
    search_cfg: SearchConfig,
    requested_thr_splits: int,
) -> Dict[str, Any]:
    scorer = get_scorer_name(primary_metric)
    g = None if groups is None else np.asarray(groups).astype(object)
    split_scores: List[float] = []

    for split_idx, (itr, ival) in enumerate(split_indices):
        est = clone(pipe_template)
        if params:
            est.set_params(**params)

        X_itr, X_ival = X[itr], X[ival]
        y_itr, y_ival = y[itr], y[ival]
        g_itr = None if g is None else g[itr]
        g_ival = None if g is None else g[ival]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("default")
                est.fit(X_itr, y_itr)
            y_score_rows = extract_binary_score_1d(est, X_ival)

            thr = 0.5
            if scorer == "balanced_accuracy" and str(threshold_mode).lower().strip() == "youden":
                thr_cv = make_adaptive_inner_cv(
                    y_itr,
                    g_itr,
                    seed=int(search_cfg.random_state) + cand_idx * 997 + split_idx,
                    requested_splits=requested_thr_splits,
                )
                if thr_cv is not None:
                    thr = tune_threshold_inner_cv(
                        estimator=est,
                        X_tr=X_itr,
                        y_tr=y_itr,
                        groups_tr=g_itr,
                        inner_cv=thr_cv,
                        metric_level=metric_level,
                        agg=group_score_agg,
                    )

            split_score = _score_search_fold(
                y_true=y_ival,
                y_score_rows=y_score_rows,
                groups_val=g_ival,
                metric_level=metric_level,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                threshold=thr,
                group_score_agg=group_score_agg,
            )
        except Exception:
            split_score = float("nan")

        split_scores.append(float(split_score))

    score_arr = np.asarray(split_scores, dtype=float)
    mean_score = float(np.mean(score_arr)) if score_arr.size and np.isfinite(score_arr).all() else -np.inf
    return {"cand_idx": int(cand_idx), "mean_score": float(mean_score), "params": dict(params)}


def fit_with_search(
    *,
    pipe_template: Any,
    search_cfg: SearchConfig,
    param_list: List[Dict[str, Any]],
    inner_cv: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
    verbose: int = 0,
    model_tag: str = "model",
) -> Tuple[Any, Dict[str, Any]]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)
    scorer = get_scorer_name(primary_metric)

    if not _search_uses_manual_cv(
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        groups=g,
    ):
        search = build_search(clone(pipe_template), search_cfg, param_list, inner_cv, scoring=scorer)
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            if _is_group_aware(g):
                search.fit(X, y, groups=g)
            else:
                search.fit(X, y)
        if not np.isfinite(search.best_score_):
            raise ValueError("No configuration completed all inner folds.")
        return search.best_estimator_, dict(search.best_params_)

    candidates = _candidate_param_iter(param_list, search_cfg)
    if len(candidates) == 0:
        raise ValueError("No parameter candidates generated for manual search.")

    requested_thr_splits = int(getattr(inner_cv, "n_splits", 3))
    inner_groups = g if _is_group_aware(g) else None
    split_indices = [(np.asarray(tr), np.asarray(val)) for tr, val in inner_cv.split(X, y, groups=inner_groups)]

    manual_workers = _resolved_n_jobs(search_cfg.n_jobs, n_tasks=len(candidates))
    if manual_workers > 1 and len(candidates) > 1:
        eval_rows = Parallel(n_jobs=manual_workers, prefer="processes")(
            delayed(_evaluate_manual_search_candidate)(
                cand_idx=int(cand_idx),
                params=dict(params),
                pipe_template=pipe_template,
                split_indices=split_indices,
                X=X,
                y=y,
                groups=g,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                metric_level=metric_level,
                group_score_agg=group_score_agg,
                search_cfg=search_cfg,
                requested_thr_splits=requested_thr_splits,
            )
            for cand_idx, params in enumerate(candidates)
        )
    else:
        eval_rows = [
            _evaluate_manual_search_candidate(
                cand_idx=int(cand_idx),
                params=dict(params),
                pipe_template=pipe_template,
                split_indices=split_indices,
                X=X,
                y=y,
                groups=g,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                metric_level=metric_level,
                group_score_agg=group_score_agg,
                search_cfg=search_cfg,
                requested_thr_splits=requested_thr_splits,
            )
            for cand_idx, params in enumerate(candidates)
        ]

    best_score = -np.inf
    best_params: Dict[str, Any] = {}
    best_idx = -1
    for row in eval_rows:
        cand_idx = int(row.get("cand_idx", -1))
        mean_score = float(row.get("mean_score", -np.inf))
        params = dict(row.get("params", {}))
        if (mean_score > best_score) or (np.isclose(mean_score, best_score, equal_nan=False) and (best_idx < 0 or cand_idx < best_idx)):
            best_score = mean_score
            best_params = params
            best_idx = cand_idx

    if not np.isfinite(best_score):
        raise ValueError("All candidate configurations failed inner validation.")
    best_est = clone(pipe_template)
    if best_params:
        best_est.set_params(**best_params)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        best_est.fit(X, y)

    if verbose >= 2:
        mode = "manual-group" if (_is_group_aware(g) and str(metric_level).lower().strip() == "group") else "manual-threshold"
        print(f"[{model_tag}] selected via {mode} search: score={best_score:.6f}, params={best_params}, workers={manual_workers}")

    return best_est, best_params


def make_pipeline_template(clf: Any) -> ImbPipeline:
    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("selector", "passthrough"),
        ("post_selector_scaler", "passthrough"),
        ("sampler", "passthrough"),
        ("clf", clone(clf)),
    ])


def _is_group_aware(groups: Optional[np.ndarray]) -> bool:
    if groups is None:
        return False
    g = np.asarray(groups)
    return np.unique(g).size != g.shape[0]


class _ParticipantKFold(StratifiedGroupKFold):
    """Stratify participants and then expand each partition to its rows."""

    def split(self, X, y, groups=None):
        if groups is None or len(groups) != len(y) or pd.isna(groups).any():
            raise ValueError("One nonmissing participant key is required per row.")
        codes, keys = pd.factorize(np.asarray(groups), sort=False)
        labels = pd.Series(y).groupby(codes, sort=True)
        if (labels.nunique() != 1).any():
            raise ValueError("Inconsistent outcome within a participant.")
        splitter = StratifiedKFold(self.n_splits, shuffle=self.shuffle, random_state=self.random_state)
        for train, test in splitter.split(keys, labels.first().to_numpy()):
            yield np.flatnonzero(np.isin(codes, train)), np.flatnonzero(np.isin(codes, test))


def make_outer_splits(X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray], cfg: CVConfig) -> List[Tuple[np.ndarray, np.ndarray]]:
    if cfg.outer_repeats < 1 or cfg.outer_splits < 2 or cfg.outer_splits > _max_feasible_splits(y, groups):
        raise ValueError("Infeasible outer cross-validation configuration.")
    if _is_group_aware(groups):
        splits = []
        for rep in range(int(cfg.outer_repeats)):
            splitter = _ParticipantKFold(cfg.outer_splits, shuffle=True, random_state=int(cfg.seed) + rep)
            splits.extend(splitter.split(X, y, groups=groups))
        return splits
    splitter = RepeatedStratifiedKFold(n_splits=cfg.outer_splits, n_repeats=cfg.outer_repeats, random_state=cfg.seed)
    return list(splitter.split(X, y))


def make_inner_cv(y: np.ndarray, groups: Optional[np.ndarray], seed: int, n_splits: int):
    cls = _ParticipantKFold if _is_group_aware(groups) else StratifiedKFold
    return cls(n_splits=int(n_splits), shuffle=True, random_state=int(seed))


def get_scorer_name(primary_metric: str) -> str:
    pm = str(primary_metric).lower().strip()
    if pm in {"roc_auc", "auc", "roc"}:
        return "roc_auc"
    if pm in {"balanced_accuracy", "bacc", "bal_acc"}:
        return "balanced_accuracy"
    raise ValueError(f"Unsupported primary_metric: {primary_metric}")


def get_model_rank_keys(primary_metric: str) -> Tuple[str, str]:
    scorer = get_scorer_name(primary_metric)
    if scorer == "roc_auc":
        return "pooled_auc", "mean_auc"
    return "pooled_balanced_accuracy", "mean_balanced_accuracy"


def sort_summary_by_primary_metric(df: pd.DataFrame, primary_metric: str) -> pd.DataFrame:
    keys = ["pooled_" + metric for metric in ("balanced_accuracy", "auc", "accuracy", "sensitivity", "specificity", "f1")]
    if not df.empty and set(keys).issubset(df.columns):
        if df[keys].isna().any().any():
            raise ValueError("Composite ranking requires all six pooled performance metrics.")
        df = df.copy()
        df["mean_rank"] = df[keys].rank(ascending=False, method="average").mean(axis=1)
        return df.sort_values(["mean_rank", "pooled_auc", "model"], ascending=[True, False, True]).reset_index(drop=True)
    rank_key, fallback_key = get_model_rank_keys(primary_metric)
    sort_cols = [c for c in [rank_key, fallback_key] if c in df.columns]
    if not sort_cols or df.empty:
        return df
    return df.sort_values(sort_cols, ascending=[False] * len(sort_cols)).reset_index(drop=True)


def _class_counts_binary(y: np.ndarray) -> Tuple[int, int]:
    y = np.asarray(y).astype(int).reshape(-1)
    return int(np.sum(y == 0)), int(np.sum(y == 1))


def _split_reference_labels(y: np.ndarray, groups: Optional[np.ndarray]) -> np.ndarray:
    y = np.asarray(y).astype(int).reshape(-1)
    if groups is None or not _is_group_aware(groups):
        return y
    g = np.asarray(groups).astype(object)
    return pd.DataFrame({"g": g, "y": y}).groupby("g", sort=False)["y"].first().values.astype(int)


def compute_effective_cv_config(y: np.ndarray, groups: Optional[np.ndarray], cfg: CVConfig) -> CVConfig:
    """
    Clamp outer/inner split counts to values that are feasible for the current dataset.

    - outer_splits must not exceed the minority count in the splitting unit
      (rows for row-level CV, groups for group-aware CV).
    - inner_splits must not exceed the minimum expected minority count inside the
      outer-training partition.

    This prevents hidden fold failures and makes the run configuration explicit.
    """
    y = np.asarray(y).astype(int).reshape(-1)
    y_ref = _split_reference_labels(y, groups)
    n0_ref, n1_ref = _class_counts_binary(y_ref)
    min_ref = min(n0_ref, n1_ref)
    if min_ref < 2:
        raise ValueError(f"At least two samples/groups per class are required for CV. Got class counts={n0_ref}/{n1_ref}.")

    outer_req = int(cfg.outer_splits)
    outer_eff = min(outer_req, min_ref)
    if outer_eff < 2:
        raise ValueError(f"Effective outer_splits became {outer_eff}. Reduce task sparsity or change data.")

    min_inner_available = int(math.floor(min_ref * (outer_eff - 1) / float(outer_eff)))
    inner_req = int(cfg.inner_splits)
    inner_eff = min(inner_req, min_inner_available)
    if inner_eff < 2:
        raise ValueError(
            f"Effective inner_splits became {inner_eff} after accounting for the outer-training partition. "
            f"Requested outer_splits={outer_req}, inner_splits={inner_req}, minority split-unit count={min_ref}."
        )

    return CVConfig(
        outer_splits=int(outer_eff),
        outer_repeats=int(cfg.outer_repeats),
        inner_splits=int(inner_eff),
        seed=int(cfg.seed),
    )


def estimate_safe_inner_train_minority_rows(y: np.ndarray, cfg: CVConfig) -> int:
    """
    Conservative lower bound on the minority-row count inside an inner-training fold.
    Used to cap k-neighbors for SMOTE-like samplers and avoid invalid candidates.
    """
    y = np.asarray(y).astype(int).reshape(-1)
    n0_row, n1_row = _class_counts_binary(y)
    min_rows = min(n0_row, n1_row)

    outer_eff = int(cfg.outer_splits)
    inner_eff = int(cfg.inner_splits)

    after_outer = int(math.floor(min_rows * (outer_eff - 1) / float(outer_eff)))
    after_inner = int(math.floor(after_outer * (inner_eff - 1) / float(inner_eff)))
    return max(1, int(after_inner))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def extract_binary_score_1d(estimator: Any, X: np.ndarray, pos_label: int = 1) -> np.ndarray:
    classes = getattr(estimator, "classes_", None)

    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        proba = np.asarray(proba)
        if proba.ndim == 2:
            if classes is None:
                return proba[:, int(pos_label)].astype(float)
            classes_list = list(classes)
            if int(pos_label) not in classes_list:
                raise ValueError(f"pos_label={pos_label} not in estimator.classes_={classes_list}")
            return proba[:, classes_list.index(int(pos_label))].astype(float)

    if hasattr(estimator, "decision_function"):
        dec = np.asarray(estimator.decision_function(X)).reshape(-1).astype(float)
        if classes is not None and len(classes) == 2 and int(pos_label) == int(classes[0]):
            dec = -dec
        return _sigmoid(dec)

    pred = estimator.predict(X)
    return np.asarray(pred).astype(float).reshape(-1)


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """
    Robust binary metrics. Undefined quantities return NaN (not 0),
    preventing misleading values (e.g., sklearn balanced_accuracy=1.0 for single-class folds).
    """
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_pred = np.asarray(y_pred).astype(int).reshape(-1)
    y_score = np.asarray(y_score).astype(float).reshape(-1)

    if y_true.size == 0:
        return {k: float("nan") for k in ["accuracy", "balanced_accuracy", "precision", "sensitivity",
                                         "specificity", "f1", "auc"]}

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    acc = float((tp + tn) / max(1, (tp + tn + fp + fn)))

    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    bacc = float((sens + spec) / 2.0) if (np.isfinite(sens) and np.isfinite(spec)) else float("nan")

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")

    try:
        auc = float(roc_auc_score(y_true, y_score))
    except Exception:
        auc = float("nan")

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "precision": prec,
        "sensitivity": sens,
        "specificity": spec,
        "f1": f1,
        "auc": auc,
    }


# Optimize decision threshold via Youden's J exclusively on outer-training predictions.
def choose_threshold_youden(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if np.unique(y_true).size != 2 or not np.isfinite(y_score).all():
        raise ValueError("Youden calibration requires both classes and finite validation scores.")
    fpr, tpr, thresholds = roc_curve(y_true, y_score, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr - fpr)[finite])])


def _prepare_eval_units(y: np.ndarray, groups: Optional[np.ndarray], metric_level: str) -> Dict[str, Any]:
    metric_level = str(metric_level).lower().strip()
    if metric_level not in {"row", "group"}:
        raise ValueError("metric_level must be row or group")

    y = np.asarray(y).astype(int).reshape(-1)

    if metric_level == "row" or groups is None:
        if groups is not None:
            g = np.asarray(groups).astype(object)
            if np.unique(g).size == y.shape[0]:
                unit_ids = g.copy()
            else:
                unit_ids = np.array([str(i) for i in range(y.shape[0])], dtype=object)
        else:
            unit_ids = np.array([str(i) for i in range(y.shape[0])], dtype=object)
        return {"metric_level": "row", "unit_ids": unit_ids, "unit_y": y.copy(), "row_to_unit": unit_ids}

    g = np.asarray(groups).astype(object)
    df_map = pd.DataFrame({"g": g, "y": y})
    y_by_g = df_map.groupby("g", sort=False)["y"].nunique()
    bad = y_by_g[y_by_g > 1]
    if len(bad) > 0:
        raise ValueError(f"Inconsistent labels within groups: {bad.index.tolist()[:5]} ...")

    unit_ids = df_map.groupby("g", sort=False).size().index.values.astype(object)
    unit_y = df_map.groupby("g", sort=False)["y"].first().values.astype(int)
    return {"metric_level": "group", "unit_ids": unit_ids, "unit_y": unit_y, "row_to_unit": g}


def _aggregate_scores_by_unit(y_score_rows: np.ndarray, row_to_unit: np.ndarray, unit_ids: np.ndarray, agg: str = "mean") -> np.ndarray:
    agg = str(agg).lower().strip()
    if agg not in {"mean", "median"}:
        raise ValueError("agg must be mean or median")
    df = pd.DataFrame({"unit": row_to_unit.astype(object), "score": np.asarray(y_score_rows, dtype=float)})
    if agg == "mean":
        s = df.groupby("unit", sort=False)["score"].mean()
    else:
        s = df.groupby("unit", sort=False)["score"].median()
    return s.reindex(unit_ids).values.astype(float)


def tune_threshold_inner_cv(
    estimator: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: Optional[np.ndarray],
    inner_cv: Any,
    metric_level: str,
    agg: str = "mean",
) -> float:
    y_tr = np.asarray(y_tr).astype(int)
    if inner_cv is None or np.unique(y_tr).size < 2:
        raise ValueError("Threshold calibration requires a valid inner split and both classes.")
    group_aware = _is_group_aware(groups_tr)
    oof_scores = np.full(len(y_tr), np.nan)
    used = np.zeros(len(y_tr), dtype=int)
    for itr, ival in inner_cv.split(X_tr, y_tr, groups=groups_tr if group_aware else None):
        if np.intersect1d(itr, ival).size or (group_aware and np.intersect1d(groups_tr[itr], groups_tr[ival]).size):
            raise ValueError("Overlapping training and calibration partitions.")
        est = clone(estimator).fit(X_tr[itr], y_tr[itr])
        oof_scores[ival] = extract_binary_score_1d(est, X_tr[ival])
        used[ival] += 1
    if not np.all(used == 1) or not np.isfinite(oof_scores).all():
        raise ValueError("Every training observation needs one finite calibration score.")

    if str(metric_level).lower().strip() == "group" and group_aware and groups_tr is not None:
        eval_info = _prepare_eval_units(y_tr, groups_tr, metric_level="group")
        y_unit = eval_info["unit_y"]
        unit_ids = eval_info["unit_ids"]
        row_to_unit = eval_info["row_to_unit"]
        score_unit = _aggregate_scores_by_unit(oof_scores, row_to_unit, unit_ids, agg=agg)
        return choose_threshold_youden(y_unit, score_unit)

    return choose_threshold_youden(y_tr, oof_scores)


def _selection_mask(selector, n_features: int) -> np.ndarray:
    if selector is None or selector == "passthrough":
        return np.ones(n_features, dtype=bool)
    mask = np.asarray(selector.get_support(), dtype=bool)
    if mask.shape != (n_features,) or not mask.any():
        raise ValueError("Cannot align selected features with original predictors.")
    return mask


def _component_key(obj: Any) -> str:
    if obj is None:
        return "None"
    if isinstance(obj, str):
        return obj
    name = obj.__class__.__name__
    if isinstance(obj, CovariateProtector):
        try:
            base = obj.base_selector.__class__.__name__
            return f"CovariateProtector[{base}]"
        except Exception:
            return name
    return name


def nested_cv_evaluate(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    outer_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    model_tag: str = "model",
    verbose: int = 0,
    n_jobs_inner: int = 1,
    group_score_agg: str = "mean",
) -> Dict[str, Any]:
    """
    Returns:
      fold_metrics_df
      y_unit, oof_pred, oof_score
      pooled_auc
      feature_freq_df, selector_counts_df, sampler_counts_df
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Expected two exact binary classes.")
    y = y.astype(int)
    if X.shape != (len(y), len(feature_names)) or np.isinf(X).any() or len(set(feature_names)) != len(feature_names):
        raise ValueError("Check matrix dimensions, feature names and infinite values.")
    g = None if groups is None else np.asarray(groups, dtype=object)
    if g is not None:
        if g.shape != y.shape or pd.isna(g).any():
            raise ValueError("Invalid participant keys.")
        g = g.astype(str)
        if (pd.Series(y).groupby(g).nunique() != 1).any():
            raise ValueError("Inconsistent labels within groups.")
    metric_level = str(metric_level).lower().strip()
    eval_info = _prepare_eval_units(y, g, metric_level=metric_level)
    unit_ids = eval_info["unit_ids"]
    row_to_unit_all = eval_info["row_to_unit"]
    if outer_splits is None:
        outer_splits = make_outer_splits(X, y, g, cfg)
    if len(outer_splits) != cfg.outer_splits * cfg.outer_repeats:
        raise ValueError("Unexpected number of outer folds.")
    for rep in range(cfg.outer_repeats):
        block = outer_splits[rep*cfg.outer_splits:(rep+1)*cfg.outer_splits]
        if not np.array_equal(np.sort(np.concatenate([te for _, te in block])), np.arange(len(y))):
            raise ValueError("Each observation must be held out once per repeat.")
        for tr, te in block:
            if not np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(len(y))):
                raise ValueError("Invalid outer partition.")
            if g is not None and np.intersect1d(g[tr], g[te]).size:
                raise ValueError("A participant occurs in both training and testing.")
            if min(np.unique(y[tr]).size, np.unique(y[te]).size) < 2:
                raise ValueError("Each partition requires both outcome classes.")
    fold_rows: List[Dict[str, Any]] = []

    feat_counts = np.zeros(len(feature_names), dtype=float)
    selector_counts: Dict[str, int] = {}
    sampler_counts: Dict[str, int] = {}

    oof_long: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_tr = None if g is None else g[tr_idx]
        g_te = None if g is None else g[te_idx]

        inner_seed = int(cfg.seed) + 1000 + fold_idx
        inner_cv = make_adaptive_inner_cv(y_tr, g_tr, seed=inner_seed, requested_splits=int(cfg.inner_splits))

        per_search_cfg = SearchConfig(
            method=search_cfg.method,
            n_iter=search_cfg.n_iter,
            n_jobs=int(n_jobs_inner),
            random_state=int(search_cfg.random_state) + fold_idx,
            error_score=search_cfg.error_score,
        )

        try:
            best_est, best_params = fit_with_search(
                pipe_template=clone(pipe_template),
                search_cfg=per_search_cfg,
                param_list=param_list,
                inner_cv=inner_cv,
                X=X_tr,
                y=y_tr,
                groups=g_tr,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                metric_level=metric_level,
                group_score_agg=group_score_agg,
                verbose=verbose,
                model_tag=f"{model_tag}/outer{fold_idx}",
            )
        except Exception as exc:
            raise RuntimeError(f"{model_tag}, outer fold {fold_idx}: model selection failed.") from exc

        thr = 0.5
        if str(threshold_mode).lower().strip() == "youden":
            thr = tune_threshold_inner_cv(
                estimator=best_est,
                X_tr=X_tr,
                y_tr=y_tr,
                groups_tr=g_tr,
                inner_cv=inner_cv,
                metric_level=metric_level,
                agg=group_score_agg,
            )

        y_score_rows = extract_binary_score_1d(best_est, X_te)
        if not np.isfinite(y_score_rows).all():
            raise ValueError("Nonfinite held-out score.")
        if metric_level == "group" and _is_group_aware(g_te) and g_te is not None:
            eval_te = _prepare_eval_units(y_te, g_te, metric_level="group")
            unit_ids_te = eval_te["unit_ids"]
            y_unit_te = eval_te["unit_y"]
            row_to_unit_te = eval_te["row_to_unit"]
            score_unit_te = _aggregate_scores_by_unit(y_score_rows, row_to_unit_te, unit_ids_te, agg=group_score_agg)
            y_pred_unit = (score_unit_te >= thr).astype(int)

            m = compute_binary_metrics(y_unit_te, y_pred_unit, score_unit_te)
            n_units = int(len(y_unit_te))
            n_pos = int(np.sum(y_unit_te == 1))
            n_neg = int(np.sum(y_unit_te == 0))

            for uid, yt, ys, yp in zip(unit_ids_te, y_unit_te, score_unit_te, y_pred_unit):
                oof_long.append({"unit_id": str(uid), "y_true": int(yt), "y_score": float(ys), "y_pred": int(yp)})

        else:
            y_pred_rows = (y_score_rows >= thr).astype(int)
            m = compute_binary_metrics(y_te, y_pred_rows, y_score_rows)
            n_units = int(len(y_te))
            n_pos = int(np.sum(y_te == 1))
            n_neg = int(np.sum(y_te == 0))

            unit_ids_te = row_to_unit_all[te_idx] if row_to_unit_all is not None else np.array(te_idx, dtype=object)
            for uid, yt, ys, yp in zip(unit_ids_te, y_te, y_score_rows, y_pred_rows):
                oof_long.append({"unit_id": str(uid), "y_true": int(yt), "y_score": float(ys), "y_pred": int(yp)})

        steps = getattr(best_est, "named_steps", {})
        sel_key = _component_key(steps.get("selector", None))
        sam_key = _component_key(steps.get("sampler", None))
        selector_counts[sel_key] = selector_counts.get(sel_key, 0) + 1
        sampler_counts[sam_key] = sampler_counts.get(sam_key, 0) + 1

        mask = _selection_mask(steps.get("selector"), len(feature_names))
        feat_counts += mask
        n_selected = int(mask.sum())

        fold_rows.append({
            "model": str(model_tag),
            "split_index": int(fold_idx),
            "repeat": int(fold_idx // max(1, int(cfg.outer_splits))),
            "fold_within_repeat": int(fold_idx % max(1, int(cfg.outer_splits))),
            "fold": int(fold_idx),
            "threshold": float(thr),
            "best_selector": sel_key,
            "best_sampler": sam_key,
            "best_params": json.dumps(json_sanitize(best_params), ensure_ascii=False),
            "n_selected_features": n_selected,
            "n_test_units": n_units,
            "n_test_pos": n_pos,
            "n_test_neg": n_neg,
            **{k: float(v) for k, v in m.items()},
        })

    fold_df = pd.DataFrame(fold_rows)

    # Realign aggregated out-of-fold predictions to unit_ids to preserve row-label correspondence.
    oof_df = pd.DataFrame(oof_long)
    if (oof_df.groupby("unit_id").size() != cfg.outer_repeats).any():
        raise RuntimeError("Incorrect number of predictions per evaluation unit.")
    score_by_unit = oof_df.groupby("unit_id", sort=False)["y_score"].mean()
    true_by_unit = oof_df.groupby("unit_id", sort=False)["y_true"].first()
    pred_by_unit = oof_df.groupby("unit_id", sort=False)["y_pred"].mean()

    unit_id_index = pd.Index([str(u) for u in unit_ids], dtype=object)
    score_by_unit = score_by_unit.reindex(unit_id_index)
    true_by_unit = true_by_unit.reindex(unit_id_index)
    pred_by_unit = pred_by_unit.reindex(unit_id_index)

    if score_by_unit.isna().any() or true_by_unit.isna().any() or pred_by_unit.isna().any():
        missing = unit_id_index[score_by_unit.isna() | true_by_unit.isna() | pred_by_unit.isna()].tolist()
        raise RuntimeError(f"OOF aggregation missing predictions for unit_ids: {missing[:10]}")

    y_unit_out = true_by_unit.values.astype(int)
    oof_score = score_by_unit.values.astype(float)
    oof_pred = (pred_by_unit.values >= 0.5).astype(int)

    pooled_auc = float("nan")
    try:
        pooled_auc = float(roc_auc_score(y_unit_out, oof_score))
    except Exception:
        pooled_auc = float("nan")

    feat_freq_df = pd.DataFrame({"feature": feature_names, "freq": feat_counts / max(1, len(outer_splits))})
    feat_freq_df = feat_freq_df.sort_values("freq", ascending=False).reset_index(drop=True)

    selector_df = pd.DataFrame({"selector": list(selector_counts.keys()), "count": list(selector_counts.values())}).sort_values("count", ascending=False)
    sampler_df = pd.DataFrame({"sampler": list(sampler_counts.keys()), "count": list(sampler_counts.values())}).sort_values("count", ascending=False)

    return {
        "fold_metrics_df": fold_df,
        "unit_ids": unit_ids,
        "y_unit": y_unit_out,
        "oof_pred": oof_pred,
        "oof_score": oof_score,
        "pooled_auc": pooled_auc,
        "feature_freq_df": feat_freq_df,
        "selector_counts_df": selector_df,
        "sampler_counts_df": sampler_df,
    }


def _permute_labels_with_seed(y_in: np.ndarray, groups: Optional[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    y_arr = np.asarray(y_in).astype(int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)

    if _is_group_aware(g):
        df_map = pd.DataFrame({"g": g, "y": y_arr})
        y_g = df_map.groupby("g", sort=False)["y"].first().values
        perm = rng.permutation(len(y_g))
        y_g_perm = y_g[perm]
        gids = df_map.groupby("g", sort=False).size().index.values
        g_to_i = {gid: i for i, gid in enumerate(gids)}
        return np.array([y_g_perm[g_to_i[gid]] for gid in g], dtype=int)

    return rng.permutation(y_arr).astype(int)


def _evaluate_fixed_cv_with_fold_params(
    *,
    X: np.ndarray,
    y_labels: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    pipe_template: Any,
    fixed_params_by_split: List[Dict[str, Any]],
    outer_splits_eval: List[Tuple[np.ndarray, np.ndarray]],
    metric_level: str,
    threshold_mode: str,
    group_score_agg: str,
    model_tag: str,
) -> Dict[str, Any]:
    y_labels = np.asarray(y_labels).astype(int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)

    eval_info = _prepare_eval_units(y_labels, g, metric_level=metric_level)
    unit_ids = eval_info["unit_ids"]
    row_to_unit_all = eval_info["row_to_unit"]

    if len(fixed_params_by_split) != len(outer_splits_eval):
        raise ValueError("fixed_params_by_split must align with outer_splits_eval")

    fold_rows: List[Dict[str, Any]] = []
    oof_long: List[Dict[str, Any]] = []

    for fold_idx, ((tr, te), fixed_params) in enumerate(zip(outer_splits_eval, fixed_params_by_split)):
        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y_labels[tr], y_labels[te]
        g_tr = None if g is None else g[tr]
        g_te = None if g is None else g[te]

        pipe = clone(pipe_template)
        if fixed_params:
            pipe.set_params(**fixed_params)

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            pipe.fit(X_tr, y_tr)

        thr = 0.5
        if str(threshold_mode).lower().strip() == "youden":
            inner_cv = make_adaptive_inner_cv(y_tr, g_tr, seed=int(cfg.seed) + 12345 + fold_idx, requested_splits=int(cfg.inner_splits))
            thr = tune_threshold_inner_cv(
                estimator=pipe,
                X_tr=X_tr,
                y_tr=y_tr,
                groups_tr=g_tr,
                inner_cv=inner_cv,
                metric_level=metric_level,
                agg=group_score_agg,
            )

        y_score_rows = extract_binary_score_1d(pipe, X_te)

        if metric_level == "group" and _is_group_aware(g_te) and g_te is not None:
            eval_te = _prepare_eval_units(y_te, g_te, metric_level="group")
            unit_ids_te = eval_te["unit_ids"]
            y_unit_te = eval_te["unit_y"]
            row_to_unit_te = eval_te["row_to_unit"]
            score_unit_te = _aggregate_scores_by_unit(y_score_rows, row_to_unit_te, unit_ids_te, agg=group_score_agg)
            y_pred_unit = (score_unit_te >= thr).astype(int)

            m = compute_binary_metrics(y_unit_te, y_pred_unit, score_unit_te)
            n_units = int(len(y_unit_te))
            n_pos = int(np.sum(y_unit_te == 1))
            n_neg = int(np.sum(y_unit_te == 0))

            for uid, yt, ys, yp in zip(unit_ids_te, y_unit_te, score_unit_te, y_pred_unit):
                oof_long.append({"unit_id": str(uid), "y_true": int(yt), "y_score": float(ys), "y_pred": int(yp)})
        else:
            y_pred_rows = (y_score_rows >= thr).astype(int)
            m = compute_binary_metrics(y_te, y_pred_rows, y_score_rows)
            n_units = int(len(y_te))
            n_pos = int(np.sum(y_te == 1))
            n_neg = int(np.sum(y_te == 0))

            unit_ids_te = row_to_unit_all[te] if row_to_unit_all is not None else np.array(te, dtype=object)
            for uid, yt, ys, yp in zip(unit_ids_te, y_te, y_score_rows, y_pred_rows):
                oof_long.append({"unit_id": str(uid), "y_true": int(yt), "y_score": float(ys), "y_pred": int(yp)})

        steps = getattr(pipe, "named_steps", {})
        sel_key = _component_key(steps.get("selector", None))
        sam_key = _component_key(steps.get("sampler", None))

        n_selected = int(_selection_mask(steps.get("selector"), len(feature_names)).sum())

        fold_rows.append({
            "model": str(model_tag),
            "split_index": int(fold_idx),
            "repeat": int(fold_idx // max(1, int(cfg.outer_splits))),
            "fold_within_repeat": int(fold_idx % max(1, int(cfg.outer_splits))),
            "fold": int(fold_idx),
            "threshold": float(thr),
            "best_selector": sel_key,
            "best_sampler": sam_key,
            "best_params": json.dumps(json_sanitize(fixed_params), ensure_ascii=False),
            "n_selected_features": n_selected,
            "n_test_units": n_units,
            "n_test_pos": n_pos,
            "n_test_neg": n_neg,
            **{k: float(v) for k, v in m.items()},
        })

    fold_df = pd.DataFrame(fold_rows)

    oof_df = pd.DataFrame(oof_long)
    if (oof_df.groupby("unit_id").size() != cfg.outer_repeats).any():
        raise RuntimeError("Incorrect number of predictions per evaluation unit.")
    score_by_unit = oof_df.groupby("unit_id", sort=False)["y_score"].mean()
    true_by_unit = oof_df.groupby("unit_id", sort=False)["y_true"].first()
    pred_by_unit = oof_df.groupby("unit_id", sort=False)["y_pred"].mean()

    unit_id_index = pd.Index([str(u) for u in unit_ids], dtype=object)
    score_by_unit = score_by_unit.reindex(unit_id_index)
    true_by_unit = true_by_unit.reindex(unit_id_index)
    pred_by_unit = pred_by_unit.reindex(unit_id_index)

    if score_by_unit.isna().any() or true_by_unit.isna().any() or pred_by_unit.isna().any():
        missing = unit_id_index[score_by_unit.isna() | true_by_unit.isna() | pred_by_unit.isna()].tolist()
        raise RuntimeError(f"OOF aggregation missing predictions for unit_ids: {missing[:10]}")

    y_unit_out = true_by_unit.values.astype(int)
    oof_score = score_by_unit.values.astype(float)
    oof_pred = (pred_by_unit.values >= 0.5).astype(int)

    pooled_auc = float("nan")
    try:
        pooled_auc = float(roc_auc_score(y_unit_out, oof_score))
    except Exception:
        pooled_auc = float("nan")

    return {
        "fold_metrics_df": fold_df,
        "unit_ids": unit_ids,
        "y_unit": y_unit_out,
        "oof_pred": oof_pred,
        "oof_score": oof_score,
        "pooled_auc": pooled_auc,
    }


def _fit_fixed_params_by_outer_split(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> List[Dict[str, Any]]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)

    params_by_split: List[Dict[str, Any]] = []
    for fold_idx, (tr, _) in enumerate(outer_splits):
        X_tr, y_tr = X[tr], y[tr]
        g_tr = None if g is None else g[tr]
        inner_cv = make_adaptive_inner_cv(y_tr, g_tr, seed=int(cfg.seed) + 999 + fold_idx, requested_splits=int(cfg.inner_splits))
        try:
            _, best_params = fit_with_search(
                pipe_template=clone(pipe_template),
                search_cfg=SearchConfig(
                    method=search_cfg.method,
                    n_iter=search_cfg.n_iter,
                    n_jobs=search_cfg.n_jobs,
                    random_state=int(search_cfg.random_state) + fold_idx,
                    error_score=search_cfg.error_score,
                ),
                param_list=param_list,
                inner_cv=inner_cv,
                X=X_tr,
                y=y_tr,
                groups=g_tr,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                metric_level=metric_level,
                group_score_agg=group_score_agg,
                verbose=0,
                model_tag=f"perm_fixed_outer{fold_idx}",
            )
        except Exception as exc:
            raise RuntimeError("Fixed-parameter selection failed.") from exc
        params_by_split.append(dict(best_params))

    return params_by_split


def _run_full_permutation_worker(
    *,
    perm_idx: int,
    perm_seed: int,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    metric_level: str,
    threshold_mode: str,
    primary_metric: str,
    group_score_agg: str,
    n_boot: int,
) -> Dict[str, Any]:
    y_perm = _permute_labels_with_seed(y, groups, seed=int(perm_seed))
    perm_outer_splits = make_outer_splits(X, y_perm, groups, cfg)
    res = nested_cv_evaluate(
        X=X, y=y_perm, groups=groups, feature_names=feature_names,
        cfg=cfg, search_cfg=search_cfg, pipe_template=pipe_template, param_list=param_list,
        primary_metric=primary_metric, threshold_mode=threshold_mode, metric_level=metric_level,
        outer_splits=perm_outer_splits, model_tag=f"perm_{perm_idx}", verbose=0, n_jobs_inner=search_cfg.n_jobs,
        group_score_agg=group_score_agg,
    )
    row = build_evaluation_summary_row(
        identifier_fields={"analysis": "permutation", "perm": int(perm_idx)},
        fold_df=res["fold_metrics_df"],
        res=res,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        group_score_agg=group_score_agg,
        n_boot=0,
        seed=int(perm_seed),
    )
    fold_df = res["fold_metrics_df"].copy()
    fold_df.insert(0, "analysis", "permutation")
    fold_df.insert(1, "perm", int(perm_idx))
    return {"perm": int(perm_idx), "row": row, "fold_df": fold_df}


def _run_fixed_permutation_worker(
    *,
    perm_idx: int,
    perm_seed: int,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    pipe_template: Any,
    fixed_params_by_split: List[Dict[str, Any]],
    outer_splits_eval: List[Tuple[np.ndarray, np.ndarray]],
    metric_level: str,
    threshold_mode: str,
    group_score_agg: str,
    primary_metric: str,
    n_boot: int,
) -> Dict[str, Any]:
    y_perm = _permute_labels_with_seed(y, groups, seed=int(perm_seed))
    res = _evaluate_fixed_cv_with_fold_params(
        X=X,
        y_labels=y_perm,
        groups=groups,
        feature_names=feature_names,
        cfg=cfg,
        pipe_template=pipe_template,
        fixed_params_by_split=fixed_params_by_split,
        outer_splits_eval=outer_splits_eval,
        metric_level=metric_level,
        threshold_mode=threshold_mode,
        group_score_agg=group_score_agg,
        model_tag=f"perm_{perm_idx}",
    )
    row = build_evaluation_summary_row(
        identifier_fields={"analysis": "permutation", "perm": int(perm_idx)},
        fold_df=res["fold_metrics_df"],
        res=res,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        group_score_agg=group_score_agg,
        n_boot=0,
        seed=int(perm_seed),
    )
    fold_df = res["fold_metrics_df"].copy()
    fold_df.insert(0, "analysis", "permutation")
    fold_df.insert(1, "perm", int(perm_idx))
    return {"perm": int(perm_idx), "row": row, "fold_df": fold_df}


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(int(seed))
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n = y_true.shape[0]
    metric_keys = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "auc"]
    if n <= 1 or int(n_boot) <= 0:
        return {k: (float("nan"), float("nan")) for k in metric_keys}

    metrics = {k: [] for k in metric_keys}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        m = compute_binary_metrics(y_true[idx], y_pred[idx], y_score[idx])
        for k in metrics.keys():
            v = float(m.get(k, float("nan")))
            metrics[k].append(v)

    ci: Dict[str, Tuple[float, float]] = {}
    for k, arr in metrics.items():
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        if a.size < 50:
            ci[k] = (float("nan"), float("nan"))
        else:
            ci[k] = (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975)))
    return ci


_SUMMARY_METRIC_KEYS = ["auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]


def build_evaluation_summary_row(
    *,
    identifier_fields: Dict[str, Any],
    fold_df: pd.DataFrame,
    res: Dict[str, Any],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Build a model/combination summary row with the same evaluation schema everywhere.
    This keeps summary_by_model and combination_summary aligned.
    """
    fdf = fold_df.copy()
    ci = bootstrap_ci(res["y_unit"], res["oof_pred"], res["oof_score"], n_boot=int(n_boot), seed=int(seed))
    pooled_m = compute_binary_metrics(res["y_unit"], res["oof_pred"], res["oof_score"])

    def _mean(col: str) -> float:
        if col not in fdf.columns:
            return float("nan")
        v = fdf[col].astype(float).values
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if v.size else float("nan")

    def _sd(col: str) -> float:
        if col not in fdf.columns:
            return float("nan")
        v = fdf[col].astype(float).values
        v = v[np.isfinite(v)]
        return float(np.std(v, ddof=1)) if v.size > 1 else float("nan")

    row: Dict[str, Any] = {}
    for k, v in identifier_fields.items():
        row[str(k)] = v

    row.update({
        "primary_metric": str(primary_metric),
        "threshold_mode": str(threshold_mode),
        "group_score_agg": str(group_score_agg),
        "metric_level": str(metric_level),
        "n_outer_folds": int(len(fdf)),
        "n_valid_auc_folds": int(np.sum(np.isfinite(fdf["auc"].astype(float).values))) if "auc" in fdf.columns else 0,
        "n_valid_balanced_accuracy_folds": int(np.sum(np.isfinite(fdf["balanced_accuracy"].astype(float).values))) if "balanced_accuracy" in fdf.columns else 0,
        "n_units_total": int(len(res["y_unit"])),
        "n_pos_total": int(np.sum(res["y_unit"] == 1)),
        "n_neg_total": int(np.sum(res["y_unit"] == 0)),
    })

    row["mean_auc"] = _mean("auc")
    row["sd_auc"] = _sd("auc")
    row["pooled_auc"] = float(res.get("pooled_auc", float("nan")))
    row["ci_auc_low"] = float(ci.get("auc", (float("nan"), float("nan")))[0])
    row["ci_auc_high"] = float(ci.get("auc", (float("nan"), float("nan")))[1])

    for metric in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]:
        row[f"mean_{metric}"] = _mean(metric)
        row[f"sd_{metric}"] = _sd(metric)
        row[f"pooled_{metric}"] = float(pooled_m.get(metric, float("nan")))
        row[f"ci_{metric}_low"] = float(ci.get(metric, (float("nan"), float("nan")))[0])
        row[f"ci_{metric}_high"] = float(ci.get(metric, (float("nan"), float("nan")))[1])

    return row


def _normalize_permutation_stat_name(stat: str) -> str:
    key = str(stat).lower().strip()
    mapping = {
        "auc": "pooled_auc",
        "roc_auc": "pooled_auc",
        "pooled_auc": "pooled_auc",
        "accuracy": "pooled_accuracy",
        "pooled_accuracy": "pooled_accuracy",
        "balanced_accuracy": "pooled_balanced_accuracy",
        "bacc": "pooled_balanced_accuracy",
        "bal_acc": "pooled_balanced_accuracy",
        "pooled_balanced_accuracy": "pooled_balanced_accuracy",
        "sensitivity": "pooled_sensitivity",
        "pooled_sensitivity": "pooled_sensitivity",
        "specificity": "pooled_specificity",
        "pooled_specificity": "pooled_specificity",
        "precision": "pooled_precision",
        "pooled_precision": "pooled_precision",
        "f1": "pooled_f1",
        "pooled_f1": "pooled_f1",
        "mean_auc": "mean_auc",
        "mean_accuracy": "mean_accuracy",
        "mean_balanced_accuracy": "mean_balanced_accuracy",
        "mean_sensitivity": "mean_sensitivity",
        "mean_specificity": "mean_specificity",
        "mean_precision": "mean_precision",
        "mean_f1": "mean_f1",
    }
    return mapping.get(key, str(stat).strip())


def _adjust_candidate_tests(summary: pd.DataFrame, count: int) -> None:
    """Bound multiplicity across the screened candidates for each prespecified metric."""
    summary["screened_candidates"] = count
    for column in list(summary):
        if column.startswith("p_value_one_sided_"):
            summary["bonferroni_" + column] = (summary[column] * count).clip(upper=1.0)


def permutation_test(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    metric_level: str,
    threshold_mode: str,
    primary_metric: str,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
    n_permutations: int,
    seed: int,
    stats: List[str],
    strategy: str = "full",
    verbose: int = 0,
    group_score_agg: str = "mean",
    n_boot: int = 2000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Permutation test.

    strategy
      - full : re-run nested CV for each permutation (most correct, expensive)
      - fixed: tune hyperparameters once per observed outer-training fold, then reuse those fold-specific
               hyperparameters for all permutations on the same fixed outer splits (faster, approximate).
    """
    X = np.asarray(X, dtype=float)
    if np.ndim(y) != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Permutation testing requires exact binary labels.")
    if n_permutations < 1:
        raise ValueError("At least one permutation is required.")
    y = np.asarray(y, dtype=int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)

    strategy = str(strategy).lower().strip()
    if strategy not in {"full", "fixed"}:
        raise ValueError("strategy must be full or fixed")

    stats = [str(s).strip() for s in stats if str(s).strip()]
    if not stats:
        stats = ["pooled_auc"]

    metric_level_eff = str(metric_level).lower().strip()
    obs_outer_splits = outer_splits if outer_splits is not None else make_outer_splits(X, y, g, cfg)
    fold_rows_for_export: List[pd.DataFrame] = []
    perm_workers = _resolved_n_jobs(search_cfg.n_jobs, n_tasks=max(1, int(n_permutations)))
    rng = np.random.default_rng(int(seed))
    perm_seeds = [int(s) for s in rng.integers(0, np.iinfo(np.int32).max, size=max(0, int(n_permutations)))]

    def _build_summary_row(res: Dict[str, Any], *, identifier_fields: Dict[str, Any], row_seed: int) -> Dict[str, Any]:
        return build_evaluation_summary_row(
            identifier_fields=identifier_fields,
            fold_df=res["fold_metrics_df"],
            res=res,
            primary_metric=primary_metric,
            threshold_mode=threshold_mode,
            metric_level=metric_level_eff,
            group_score_agg=group_score_agg,
            n_boot=int(n_boot),
            seed=int(row_seed),
        )

    if strategy == "full":
        full_search_cfg = SearchConfig(
            method=search_cfg.method,
            n_iter=search_cfg.n_iter,
            n_jobs=1,
            random_state=search_cfg.random_state,
            error_score=search_cfg.error_score,
        )

        obs_res = nested_cv_evaluate(
            X=X, y=y, groups=g, feature_names=feature_names,
            cfg=cfg, search_cfg=full_search_cfg, pipe_template=pipe_template, param_list=param_list,
            primary_metric=primary_metric, threshold_mode=threshold_mode, metric_level=metric_level_eff,
            outer_splits=obs_outer_splits, model_tag="observed", verbose=verbose, n_jobs_inner=full_search_cfg.n_jobs,
            group_score_agg=group_score_agg,
        )
        observed_row = _build_summary_row(obs_res, identifier_fields={"analysis": "observed", "perm": -1}, row_seed=int(seed))
        obs_fold_df = obs_res["fold_metrics_df"].copy()
        obs_fold_df.insert(0, "analysis", "observed")
        obs_fold_df.insert(1, "perm", -1)
        fold_rows_for_export.append(obs_fold_df)

        if perm_workers > 1 and int(n_permutations) > 1:
            perm_results = Parallel(n_jobs=perm_workers, prefer="processes")(
                delayed(_run_full_permutation_worker)(
                    perm_idx=int(p),
                    perm_seed=int(perm_seeds[p]),
                    X=X,
                    y=y,
                    groups=g,
                    feature_names=feature_names,
                    cfg=cfg,
                    search_cfg=full_search_cfg,
                    pipe_template=pipe_template,
                    param_list=param_list,
                    metric_level=metric_level_eff,
                    threshold_mode=threshold_mode,
                    primary_metric=primary_metric,
                    group_score_agg=group_score_agg,
                    n_boot=int(n_boot),
                )
                for p in range(int(n_permutations))
            )
        else:
            perm_results = []
            for p in range(int(n_permutations)):
                perm_results.append(
                    _run_full_permutation_worker(
                        perm_idx=int(p),
                        perm_seed=int(perm_seeds[p]),
                        X=X,
                        y=y,
                        groups=g,
                        feature_names=feature_names,
                        cfg=cfg,
                        search_cfg=full_search_cfg,
                        pipe_template=pipe_template,
                        param_list=param_list,
                        metric_level=metric_level_eff,
                        threshold_mode=threshold_mode,
                        primary_metric=primary_metric,
                        group_score_agg=group_score_agg,
                        n_boot=int(n_boot),
                    )
                )
                if verbose >= 1 and (p + 1) % max(1, int(max(1, n_permutations) // 10)) == 0:
                    print(f"[Permutation/full] {p+1}/{n_permutations} done")

        perm_results = sorted(perm_results, key=lambda d: int(d["perm"]))
        dist_rows = [d["row"] for d in perm_results]
        fold_rows_for_export.extend([d["fold_df"] for d in perm_results])
    else:
        fixed_params_by_split = _fit_fixed_params_by_outer_split(
            X=X,
            y=y,
            groups=g,
            cfg=cfg,
            search_cfg=search_cfg,
            pipe_template=pipe_template,
            param_list=param_list,
            primary_metric=primary_metric,
            threshold_mode=threshold_mode,
            metric_level=metric_level_eff,
            group_score_agg=group_score_agg,
            outer_splits=obs_outer_splits,
        )

        obs_res = _evaluate_fixed_cv_with_fold_params(
            X=X,
            y_labels=y,
            groups=g,
            feature_names=feature_names,
            cfg=cfg,
            pipe_template=pipe_template,
            fixed_params_by_split=fixed_params_by_split,
            outer_splits_eval=obs_outer_splits,
            metric_level=metric_level_eff,
            threshold_mode=threshold_mode,
            group_score_agg=group_score_agg,
            model_tag="observed",
        )
        observed_row = _build_summary_row(obs_res, identifier_fields={"analysis": "observed", "perm": -1}, row_seed=int(seed))
        obs_fold_df = obs_res["fold_metrics_df"].copy()
        obs_fold_df.insert(0, "analysis", "observed")
        obs_fold_df.insert(1, "perm", -1)
        fold_rows_for_export.append(obs_fold_df)

        if perm_workers > 1 and int(n_permutations) > 1:
            perm_results = Parallel(n_jobs=perm_workers, prefer="processes")(
                delayed(_run_fixed_permutation_worker)(
                    perm_idx=int(p),
                    perm_seed=int(perm_seeds[p]),
                    X=X,
                    y=y,
                    groups=g,
                    feature_names=feature_names,
                    cfg=cfg,
                    pipe_template=pipe_template,
                    fixed_params_by_split=fixed_params_by_split,
                    outer_splits_eval=obs_outer_splits,
                    metric_level=metric_level_eff,
                    threshold_mode=threshold_mode,
                    group_score_agg=group_score_agg,
                    primary_metric=primary_metric,
                    n_boot=int(n_boot),
                )
                for p in range(int(n_permutations))
            )
        else:
            perm_results = []
            for p in range(int(n_permutations)):
                perm_results.append(
                    _run_fixed_permutation_worker(
                        perm_idx=int(p),
                        perm_seed=int(perm_seeds[p]),
                        X=X,
                        y=y,
                        groups=g,
                        feature_names=feature_names,
                        cfg=cfg,
                        pipe_template=pipe_template,
                        fixed_params_by_split=fixed_params_by_split,
                        outer_splits_eval=obs_outer_splits,
                        metric_level=metric_level_eff,
                        threshold_mode=threshold_mode,
                        group_score_agg=group_score_agg,
                        primary_metric=primary_metric,
                        n_boot=int(n_boot),
                    )
                )
                if verbose >= 1 and (p + 1) % max(1, int(max(1, n_permutations) // 10)) == 0:
                    print(f"[Permutation/fixed] {p+1}/{n_permutations} done")

        perm_results = sorted(perm_results, key=lambda d: int(d["perm"]))
        dist_rows = [d["row"] for d in perm_results]
        fold_rows_for_export.extend([d["fold_df"] for d in perm_results])

    dist_df = pd.DataFrame(dist_rows)

    summary_row = dict(observed_row)
    summary_row["permutation_strategy"] = str(strategy)
    summary_row["n_permutations"] = int(n_permutations)
    summary_row["parallel_workers"] = int(perm_workers)
    if strategy == "fixed":
        summary_row["permutation_hyperparameter_scope"] = "outer_train_only_fixed_from_observed"
        summary_row["permutation_p_value_note"] = "approximate_conditional_fixed_hyperparameter_test"
        summary_row["outer_splits_reused_across_permutations"] = True
    else:
        summary_row["permutation_hyperparameter_scope"] = "refit_per_permutation"
        summary_row["permutation_p_value_note"] = "conditional_on_evaluated_model_family"
        summary_row["outer_splits_reused_across_permutations"] = False

    for stat in stats:
        stat_col = _normalize_permutation_stat_name(stat)
        obs_v = float(summary_row.get(stat_col, float("nan")))
        perm_v = dist_df[stat_col].astype(float).values if stat_col in dist_df.columns else np.array([])
        perm_v = perm_v[np.isfinite(perm_v)]
        if not np.isfinite(obs_v) or not perm_v.size or perm_v.size != n_permutations:
            raise ValueError(f"Incomplete permutation statistics for {stat_col}.")
        else:
            pval = float((np.sum(perm_v >= obs_v) + 1) / (perm_v.size + 1))
        summary_row[f"p_value_one_sided_{stat_col}"] = pval
        summary_row[f"n_perm_{stat_col}"] = int(perm_v.size)

    summary_df = pd.DataFrame([summary_row])
    if fold_rows_for_export:
        summary_df.attrs["permutation_fold_metrics_all"] = pd.concat(fold_rows_for_export, ignore_index=True)
    return summary_df, dist_df

def fit_best_pipeline_on_full_data(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
) -> Any:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)

    inner_cv = make_inner_cv(y, g, seed=int(cfg.seed) + 777, n_splits=int(cfg.inner_splits))
    best_est, _ = fit_with_search(
        pipe_template=clone(pipe_template),
        search_cfg=search_cfg,
        param_list=param_list,
        inner_cv=inner_cv,
        X=X,
        y=y,
        groups=g,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        group_score_agg=group_score_agg,
        verbose=0,
        model_tag="full_data_refit",
    )
    return best_est


def run_shap_analysis(best_est: Any, X: np.ndarray, feature_names: List[str], out_dir: str, seed: int) -> None:
    ensure_dir(out_dir)

    if not _HAS_SHAP:
        with open(os.path.join(out_dir, "shap_not_installed.txt"), "w", encoding="utf-8") as f:
            f.write("shap is not installed or could not be imported in this environment. Fallback XAI should be used.\n")
        return

    rng = np.random.default_rng(int(seed))

    fn = feature_names.copy()
    Xt = np.asarray(X, dtype=float)

    try:
        for step_name, step_obj in best_est.steps[:-1]:
            if step_name == "sampler" or step_obj in (None, "passthrough"):
                continue
            if step_name == "selector":
                mask = _selection_mask(step_obj, len(fn))
                fn = [name for name, keep in zip(fn, mask, strict=True) if keep]
            Xt = step_obj.transform(Xt)
    except Exception as e:
        with open(os.path.join(out_dir, "shap_transform_error.txt"), "w", encoding="utf-8") as f:
            f.write(type(e).__name__)
        raise RuntimeError("SHAP transformation failed.") from e

    n_bg = min(50, Xt.shape[0])
    n_ex = min(200, Xt.shape[0])
    bg_idx = rng.choice(Xt.shape[0], size=n_bg, replace=False)
    ex_idx = rng.choice(Xt.shape[0], size=n_ex, replace=False)
    X_bg = Xt[bg_idx]
    X_ex = Xt[ex_idx]

    clf = best_est.named_steps.get("clf", best_est)

    try:
        if hasattr(clf, "feature_importances_"):
            explainer = shap.TreeExplainer(clf)
            shap_values = explainer.shap_values(X_ex)
        elif hasattr(clf, "coef_"):
            try:
                explainer = shap.LinearExplainer(clf, X_bg)
                shap_values = explainer.shap_values(X_ex)
            except Exception:
                explainer = shap.Explainer(clf, X_bg)
                shap_values = explainer(X_ex)
        else:
            if hasattr(clf, "predict_proba"):
                f = lambda z: clf.predict_proba(z)[:, 1]
            elif hasattr(clf, "decision_function"):
                f = lambda z: _sigmoid(clf.decision_function(z).reshape(-1))
            else:
                f = lambda z: clf.predict(z).astype(float)
            explainer = shap.KernelExplainer(f, X_bg)
            shap_values = explainer.shap_values(X_ex, nsamples=200)

        if isinstance(shap_values, list):
            shap_arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
        else:
            shap_arr = np.asarray(getattr(shap_values, "values", shap_values))
            if shap_arr.ndim == 3:
                if shap_arr.shape[:2] == (X_ex.shape[0], len(fn)):
                    shap_arr = shap_arr[:, :, 1 if shap_arr.shape[2] > 1 else 0]
                elif shap_arr.shape[1:] == (X_ex.shape[0], len(fn)):
                    shap_arr = shap_arr[1 if shap_arr.shape[0] > 1 else 0]
        if shap_arr.shape != (len(X_ex), len(fn)) or not np.isfinite(shap_arr).all():
            raise ValueError("SHAP dimensions or values are invalid.")
        mean_abs = np.mean(np.abs(shap_arr), axis=0).reshape(-1)
        out = pd.DataFrame({"feature": fn, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
        save_dataframe_xlsx(out, os.path.join(out_dir, "shap_mean_abs.xlsx"), index=False)

        fig = plt.figure(figsize=(6.0, 4.0))
        top = out.head(30).iloc[::-1]
        plt.barh(np.arange(len(top)), top["mean_abs_shap"].values)
        plt.yticks(np.arange(len(top)), top["feature"].values)
        plt.xlabel("mean(|SHAP|)")
        plt.title("Top SHAP features")
        plt.tight_layout()
        save_figure(fig, os.path.join(out_dir, "shap_bar"), FigConfig(formats=("png",), dpi=300))
        plt.close(fig)
    except Exception as e:
        with open(os.path.join(out_dir, "shap_error.txt"), "w", encoding="utf-8") as f:
            f.write(type(e).__name__)
        raise RuntimeError("SHAP estimation failed.") from e


def run_xai_fallback(best_est: Any, X: np.ndarray, y: np.ndarray, feature_names: List[str], out_dir: str, seed: int, scoring: str) -> None:
    ensure_dir(out_dir)
    fn = feature_names.copy()

    steps = getattr(best_est, "named_steps", {})
    mask = _selection_mask(steps.get("selector"), len(fn))
    fn = [name for name, keep in zip(fn, mask, strict=True) if keep]

    clf = steps.get("clf", best_est)

    rows = []
    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        imp = np.abs(coef.ravel()) if coef.ndim == 1 else np.mean(np.abs(coef), axis=0)
        for f, v in zip(fn, imp.tolist(), strict=True):
            rows.append({"feature": str(f), "importance": float(v), "method": "abs_coef"})
    elif hasattr(clf, "feature_importances_"):
        imp = np.asarray(clf.feature_importances_)
        for f, v in zip(fn, imp.tolist(), strict=True):
            rows.append({"feature": str(f), "importance": float(v), "method": "feature_importances"})

    if rows:
        save_dataframe_xlsx(pd.DataFrame(rows).sort_values("importance", ascending=False), os.path.join(out_dir, "xai_native_importance.xlsx"), index=False)

    try:
        from sklearn.inspection import permutation_importance
        perm = permutation_importance(
            best_est, X, y,
            scoring=scoring,
            n_repeats=20,
            random_state=int(seed),
            n_jobs=1,
        )
        out = pd.DataFrame({"feature": feature_names, "perm_mean": perm.importances_mean, "perm_std": perm.importances_std})
        out = out.sort_values("perm_mean", ascending=False)
        save_dataframe_xlsx(out, os.path.join(out_dir, "xai_permutation_importance.xlsx"), index=False)
    except Exception as e:
        with open(os.path.join(out_dir, "xai_permutation_importance_error.txt"), "w", encoding="utf-8") as f:
            f.write(type(e).__name__)


def parse_ablation_sets(s: str) -> List[Tuple[str, str]]:
    s = str(s).strip()
    if not s:
        return [("ALL", ".*")]
    out: List[Tuple[str, str]] = []
    for chunk in s.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"Invalid ablation set '{chunk}'. Expected NAME:REGEX.")
        name, rx = chunk.split(":", 1)
        name = name.strip()
        rx = rx.strip()
        if not name:
            raise ValueError(f"Invalid ablation set '{chunk}': empty name.")
        if not rx:
            raise ValueError(f"Invalid ablation set '{chunk}': empty regex.")
        out.append((name, rx))
    return out if out else [("ALL", ".*")]


def validate_primary_vs_segment_files(
    df_primary: pd.DataFrame,
    df_segment: pd.DataFrame,
    id_col: str,
    label_col: str,
    bdi_col: Optional[str],
    out_dir: str,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Compare the subject-level file against the segment-level file aggregated by subject median.
    This is useful for checking that the primary feature table truly corresponds to the
    median-segment summary and that subject-level covariates (Group/BDI) are aligned.
    """
    ensure_dir(out_dir)

    id_col = str(id_col)
    label_col = str(label_col)
    bdi_col_resolved = bdi_col if (bdi_col is not None and bdi_col in df_primary.columns and bdi_col in df_segment.columns) else _autodetect_bdi_col(df_primary)

    feat_primary = [c for c in df_primary.columns if c not in {id_col, label_col} and (bdi_col_resolved is None or c != bdi_col_resolved)]
    feat_segment = [c for c in df_segment.columns if c not in {id_col, label_col} and (bdi_col_resolved is None or c != bdi_col_resolved)]
    shared_feat = [c for c in feat_primary if c in feat_segment]
    if not shared_feat or set(feat_primary) != set(feat_segment):
        raise ValueError("Subject and segment tables require identical feature columns.")

    p = df_primary.copy()
    s = df_segment.copy()

    for table in (p, s):
        if table[id_col].isna().any():
            raise ValueError("Missing participant key during alignment.")
        table[id_col] = table[id_col].astype(str).str.strip()
        table[shared_feat] = _validate_features(table, shared_feat)
        table[label_col] = _coerce_labels_012(table[label_col], label_col)
        for col in [label_col] + ([bdi_col_resolved] if bdi_col_resolved else []):
            if col not in table or (table.groupby(id_col)[col].nunique(dropna=False) > 1).any():
                raise ValueError("Missing or inconsistent grouping metadata during alignment.")
    ids = pd.unique(pd.concat([p[id_col], s[id_col]]))
    lookup = {key: f"unit_{i + 1}" for i, key in enumerate(ids)}
    p[id_col] = p[id_col].map(lookup)
    s[id_col] = s[id_col].map(lookup)

    dup_primary = p[p[id_col].duplicated()][id_col].astype(str).unique().tolist()
    dup_segment = s[s[id_col].duplicated()][id_col].astype(str).unique().tolist()

    agg = s.groupby(id_col, sort=False)[shared_feat].median().reset_index()
    meta_cols = [label_col] + ([bdi_col_resolved] if (bdi_col_resolved is not None and bdi_col_resolved in s.columns) else [])
    meta = s.groupby(id_col, sort=False)[meta_cols].first().reset_index()
    agg = meta.merge(agg, on=id_col, how="left")

    p_sub = p[[id_col, label_col] + ([bdi_col_resolved] if (bdi_col_resolved is not None and bdi_col_resolved in p.columns) else []) + shared_feat].copy()

    merged = p_sub.merge(
        agg,
        on=id_col,
        how="outer",
        suffixes=("_primary", "_segment_median"),
        indicator=True,
    )

    missing_in_primary = merged.loc[merged["_merge"] == "right_only", id_col].astype(str).tolist()
    missing_in_segment = merged.loc[merged["_merge"] == "left_only", id_col].astype(str).tolist()

    compare_rows = []
    both = merged.loc[merged["_merge"] == "both"].copy()
    for _, row in both.iterrows():
        rec = {id_col: str(row[id_col])}
        rec["group_match"] = bool(row[f"{label_col}_primary"] == row[f"{label_col}_segment_median"])
        if bdi_col_resolved is not None and f"{bdi_col_resolved}_primary" in both.columns and f"{bdi_col_resolved}_segment_median" in both.columns:
            bdi_p = row[f"{bdi_col_resolved}_primary"]
            bdi_s = row[f"{bdi_col_resolved}_segment_median"]
            rec["bdi_match"] = bool((pd.isna(bdi_p) and pd.isna(bdi_s)) or (pd.notna(bdi_p) and pd.notna(bdi_s) and abs(float(bdi_p) - float(bdi_s)) <= 1e-8))
            rec["bdi_primary"] = bdi_p
            rec["bdi_segment_median"] = bdi_s
        feat_diffs = []
        n_one_sided_nan = 0
        for c in shared_feat:
            a = row.get(f"{c}_primary", np.nan)
            b = row.get(f"{c}_segment_median", np.nan)
            if pd.notna(a) and pd.notna(b):
                feat_diffs.append(float(abs(a - b)))
            elif pd.notna(a) != pd.notna(b):
                n_one_sided_nan += 1
        rec["n_one_sided_nan_features"] = int(n_one_sided_nan)
        rec["mean_abs_feature_diff"] = float(np.nanmean(feat_diffs)) if len(feat_diffs) > 0 else float("nan")
        rec["max_abs_feature_diff"] = float(np.nanmax(feat_diffs)) if len(feat_diffs) > 0 else float("nan")
        compare_rows.append(rec)

    compare_df = pd.DataFrame(compare_rows)
    save_dataframe_xlsx(compare_df, os.path.join(out_dir, "primary_vs_segment_alignment.xlsx"), index=False)

    summary = {
        "n_primary_rows": int(p.shape[0]),
        "n_segment_rows": int(s.shape[0]),
        "n_unique_ids_primary": int(p[id_col].nunique()),
        "n_unique_ids_segment": int(s[id_col].nunique()),
        "duplicate_ids_primary": dup_primary,
        "duplicate_ids_segment": dup_segment,
        "missing_in_primary": missing_in_primary,
        "missing_in_segment": missing_in_segment,
        "n_shared_features": int(len(shared_feat)),
        "n_group_mismatch": int((~compare_df["group_match"]).sum()) if ("group_match" in compare_df.columns) else 0,
        "n_bdi_mismatch": int((~compare_df["bdi_match"]).sum()) if ("bdi_match" in compare_df.columns) else 0,
        "n_one_sided_nan_total": int(compare_df["n_one_sided_nan_features"].sum()) if ("n_one_sided_nan_features" in compare_df.columns) else 0,
        "mean_subject_mean_abs_feature_diff": float(compare_df["mean_abs_feature_diff"].mean()) if ("mean_abs_feature_diff" in compare_df.columns and len(compare_df) > 0) else float("nan"),
        "max_subject_max_abs_feature_diff": float(compare_df["max_abs_feature_diff"].max()) if ("max_abs_feature_diff" in compare_df.columns and len(compare_df) > 0) else float("nan"),
    }
    save_json(summary, os.path.join(out_dir, "primary_vs_segment_alignment_summary.json"))

    if strict:
        hard_fail = (
            len(dup_primary) > 0
            or len(missing_in_primary) > 0
            or len(missing_in_segment) > 0
            or int(summary.get("n_group_mismatch", 0)) > 0
            or int(summary.get("n_bdi_mismatch", 0)) > 0
            or int(summary.get("n_one_sided_nan_total", 0)) > 0
            or (
                np.isfinite(summary.get("max_subject_max_abs_feature_diff", float("nan")))
                and float(summary.get("max_subject_max_abs_feature_diff", 0.0)) > 1e-8
            )
        )
        if hard_fail:
            raise ValueError(
                "Primary subject table and segment-derived median table are not perfectly aligned. "
                "See primary_vs_segment_alignment_summary.json for details."
            )

    return summary


def _resolve_combo_options(models, combo_models, combo_selectors, n_features):
    """Validate the requested families and choose selectors for this task."""
    requested = set(combo_models or models)
    unavailable = sorted(requested.difference(models))
    if unavailable:
        raise ValueError(f"Unavailable or excluded combination models: {', '.join(unavailable)}")
    chosen = {name: spec for name, spec in models.items() if name in requested}
    selectors = combo_selectors or [s for s in _SELECTOR_KEYS if n_features > 1 or s != "rfe"]
    if n_features < 2 and any(str(s).strip().lower() == "rfe" for s in selectors):
        raise ValueError("RFE requires at least two predictors. Use passthrough for one predictor.")
    return chosen, list(selectors)


def auto_test_combinations(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    models: Dict[str, Tuple[Any, Any]],
    selector_keys: List[str],
    sampler_keys: List[str],
    protected_indices: Optional[List[int]],
    min_minority_size: int,
    metric_level: str,
    threshold_mode: str,
    primary_metric: str,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
    out_dir: str,
    n_boot: int,
    verbose: int = 1,
    group_score_agg: str = "mean",
) -> None:
    combo_dir = ensure_dir(os.path.join(out_dir, "combo_comparisons"))
    tasks: List[Tuple[str, Any, Any, str, str]] = []

    for mname, (est, mspace0) in models.items():
        mspace = [dict(d) for d in mspace0] if isinstance(mspace0, list) else dict(mspace0)
        for sel_key in selector_keys:
            for sam_key in sampler_keys:
                tasks.append((mname, est, mspace, sel_key, sam_key))

    workers, inner_n_jobs = _outer_parallel_inner_n_jobs(search_cfg.n_jobs, len(tasks))

    def _run_combo(task: Tuple[str, Any, Any, str, str]) -> Dict[str, Any]:
        mname, est, mspace, sel_key, sam_key = task
        sel_spaces = selector_spaces_from_key(sel_key, cfg.seed, len(feature_names), protected_indices)
        sam_spaces = sampler_spaces_from_key(sam_key, cfg.seed, min_minority_size)
        tag = f"{mname}__sel-{sel_key}__sam-{sam_key}"

        per_plist = build_per_model_param_list(sel_spaces, sam_spaces, mspace)
        per_pipe = make_pipeline_template(est)
        combo_search_cfg = SearchConfig(
            method=search_cfg.method,
            n_iter=search_cfg.n_iter,
            n_jobs=int(inner_n_jobs),
            random_state=search_cfg.random_state,
            error_score=search_cfg.error_score,
        )
        res = nested_cv_evaluate(
            X=X, y=y, groups=groups, feature_names=feature_names,
            cfg=cfg, search_cfg=combo_search_cfg, pipe_template=per_pipe, param_list=per_plist,
            primary_metric=primary_metric, threshold_mode=threshold_mode, metric_level=metric_level,
            outer_splits=outer_splits, model_tag=tag, verbose=0, n_jobs_inner=combo_search_cfg.n_jobs,
            group_score_agg=group_score_agg,
        )

        fdf = res["fold_metrics_df"].copy()
        fdf.insert(0, "model_family", mname)
        fdf.insert(1, "selector_key", sel_key)
        fdf.insert(2, "sampler_key", sam_key)

        row = build_evaluation_summary_row(
            identifier_fields={
                "model": tag,
                "model_family": mname,
                "selector_key": sel_key,
                "sampler_key": sam_key,
            },
            fold_df=fdf,
            res=res,
            primary_metric=primary_metric,
            threshold_mode=threshold_mode,
            metric_level=metric_level,
            group_score_agg=group_score_agg,
            n_boot=int(n_boot),
            seed=int(cfg.seed),
        )
        return {"tag": tag, "summary_row": row, "fold_df": fdf}

    if verbose >= 1 and workers > 1 and len(tasks) > 1:
        print(f"[Combo] outer parallel workers={workers}, inner_n_jobs={inner_n_jobs}")

    if workers > 1 and len(tasks) > 1:
        results = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_run_combo)(task) for task in tasks
        )
    else:
        results = []
        for task in tasks:
            if verbose >= 1:
                print(f"[Combo] {task[0]}__sel-{task[3]}__sam-{task[4]}")
            results.append(_run_combo(task))

    results = sorted(results, key=lambda d: str(d["tag"]))
    summary_df = pd.DataFrame([d["summary_row"] for d in results])
    summary_df = sort_summary_by_primary_metric(summary_df, primary_metric)
    save_dataframe_outputs(summary_df, combo_dir, "combination_summary", index=False)
    fold_rows = [d["fold_df"] for d in results]
    if fold_rows:
        save_dataframe_outputs(pd.concat(fold_rows, ignore_index=True), combo_dir, "combination_fold_metrics_all", index=False)

def run_stage(
    *,
    df0: pd.DataFrame,
    id_col: str,
    label_col: str,
    group_col: str,
    bdi_col: Optional[str],
    task: str,
    bdi_mode: str,
    feature_regex: Optional[str],
    exclude_regex: Optional[str],
    segment_strategy: str,
    segment_k: int,
    run_segment_robustness: bool,
    metric_level: str,
    primary_metric: str,
    threshold_mode: str,
    cfg: CVConfig,
    search_cfg: SearchConfig,
    n_boot: int,
    enable_xgboost: bool,
    run_permutation: bool,
    n_permutations: int,
    perm_stats: List[str],
    permutation_strategy: str,
    run_ablation: bool,
    ablation_sets: str,
    run_shap: bool,
    run_xai_fallback_flag: bool,
    models_subset: Optional[List[str]],
    selector_mode: str,
    sampler_mode: str,
    auto_test_combos_flag: bool,
    combo_models: Optional[List[str]],
    combo_selectors: Optional[List[str]],
    combo_samplers: Optional[List[str]],
    out_dir: str,
    fig_cfg: FigConfig,
    verbose: int = 1,
    group_score_agg: str = "mean",
) -> None:
    ensure_dir(out_dir)

    log_path = os.path.join(out_dir, "run.log")
    with open(log_path, "w", encoding="utf-8") as lf:
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(orig_out, lf), _Tee(orig_err, lf)
        try:
            print(f"\n[Stage] task={task}, bdi_mode={bdi_mode}, segment_strategy={segment_strategy}, seed={cfg.seed}")
            print("[Env]", env_versions())

            save_json({
                "task": task, "bdi_mode": bdi_mode, "segment_strategy": segment_strategy,
                "metric_level": metric_level, "primary_metric": primary_metric, "threshold_mode": threshold_mode,
                "requested_cv": json_sanitize(cfg), "search": json_sanitize(search_cfg),
                "selector_mode": selector_mode, "sampler_mode": sampler_mode,
                "group_score_agg": group_score_agg,
                "manual_search_triggered_when": {
                    "group_metric_with_duplicate_groups": True,
                    "balanced_accuracy_with_youden_threshold": True
                },
            }, os.path.join(out_dir, "run_config.json"))

            df0 = df0.copy()
            _check_identifiers(df0, id_col, group_col, label_col)
            if bdi_col is not None and bdi_col in {id_col, label_col, group_col}:
                raise ValueError("BDI must be a separate predictor.")
            original_cols, _, _ = build_candidate_cols(
                df0, id_col, label_col, group_col, bdi_col, bdi_mode, feature_regex, exclude_regex
            )
            df0[original_cols] = _validate_features(df0, original_cols)
            df_task, class_names = build_binary_task(df0, label_col=label_col, task=task)

            seg_tag = str(segment_strategy).lower().strip()
            df_work = df_task.copy()

            has_multi = df_work[group_col].astype(str).duplicated().any()
            if has_multi and verbose >= 1:
                print(f"[Data] multiple rows per group detected: {df_work.shape[0]} rows, {df_work[group_col].nunique()} groups")

            segment_runs: Optional[List[pd.DataFrame]] = None
            segment_pick_log: Optional[pd.DataFrame] = None

            if seg_tag == "aggregate_mean":
                df_work = aggregate_by_group(df_work, group_col=group_col, label_col=label_col, method="mean")
            elif seg_tag == "aggregate_median":
                df_work = aggregate_by_group(df_work, group_col=group_col, label_col=label_col, method="median")
            elif seg_tag == "random_sample":
                K = int(segment_k)
                segment_runs = []
                pick_rows = []
                for k in range(K):
                    df_k = sample_one_row_per_group(df_work, group_col=group_col, seed=int(cfg.seed) + k)
                    segment_runs.append(df_k.reset_index(drop=True))
                    for i, (gid, orig_idx) in enumerate(zip(df_k[group_col].values, df_k.index.values)):
                        pick_rows.append({"run": k, "group_id": str(gid), "orig_row_index": int(orig_idx), "row_pos": int(i)})
                segment_pick_log = pd.DataFrame(pick_rows)
                df_work = segment_runs[0].copy()
            elif seg_tag == "none":
                pass
            else:
                raise ValueError(f"Unknown segment_strategy: {segment_strategy}")

            cand_cols, protected_idx, bdi_resolved = build_candidate_cols(
                df_work, id_col=id_col, label_col=label_col, group_col=group_col,
                bdi_col=bdi_col, bdi_mode=bdi_mode,
                feature_regex=feature_regex, exclude_regex=exclude_regex,
            )

            X = _validate_features(df_work, cand_cols).to_numpy(dtype=float)
            y = df_work[label_col].astype(int).values
            g = df_work[group_col].astype(str).values if group_col is not None else None

            metric_level_eff = str(metric_level).lower().strip()
            if metric_level_eff == "auto":
                metric_level_eff = "group" if _is_group_aware(g) else "row"

            n0_row, n1_row = int(np.sum(y == 0)), int(np.sum(y == 1))
            min_minority_size = max(1, min(n0_row, n1_row))
            if verbose >= 1:
                print(f"[Labels-row] n0={n0_row}, n1={n1_row}, min={min_minority_size}, metric_level={metric_level_eff}")

            n0_g = n1_g = None
            if g is not None and _is_group_aware(g):
                y_by_g = pd.DataFrame({"g": g, "y": y}).groupby("g", sort=False)["y"].first().values
                n0_g, n1_g = int(np.sum(y_by_g == 0)), int(np.sum(y_by_g == 1))
                if verbose >= 1:
                    print(f"[Labels-group] n0_groups={n0_g}, n1_groups={n1_g}")

            cfg_eff = compute_effective_cv_config(y=y, groups=g, cfg=cfg)
            safe_minority_train_rows = estimate_safe_inner_train_minority_rows(y=y, cfg=cfg_eff)

            if verbose >= 1 and (cfg_eff.outer_splits != cfg.outer_splits or cfg_eff.inner_splits != cfg.inner_splits):
                print(
                    f"[CV] Requested outer/inner={cfg.outer_splits}/{cfg.inner_splits} "
                    f"-> effective outer/inner={cfg_eff.outer_splits}/{cfg_eff.inner_splits}"
                )

            save_json({
                "n_rows": int(df_work.shape[0]),
                "n_groups": int(df_work[group_col].nunique()) if group_col is not None else int(df_work.shape[0]),
                "n_features": int(len(cand_cols)),
                "features_preview": cand_cols[:10],
                "bdi_col_resolved": bdi_resolved,
                "protected_indices": protected_idx,
                "class_names": class_names,
                "row_class_counts": {"n0": int(n0_row), "n1": int(n1_row)},
                "group_class_counts": ({"n0": int(n0_g), "n1": int(n1_g)} if n0_g is not None and n1_g is not None else None),
                "requested_cv": json_sanitize(cfg),
                "effective_cv": json_sanitize(cfg_eff),
                "safe_minority_train_rows_for_samplers": int(safe_minority_train_rows),
            }, os.path.join(out_dir, "dataset_info.json"))

            models = build_candidate_models(cfg_eff.seed, enable_xgboost=enable_xgboost, search_method=search_cfg.method)
            if models_subset:
                if set(models_subset) - set(models):
                    raise ValueError("Unknown or unavailable model requested.")
                models = {k: v for k, v in models.items() if k in set(models_subset)}
            if not models:
                raise ValueError("No models selected")
            if selector_mode == "auto":
                selector_spaces = build_selector_spaces(cfg_eff.seed, len(cand_cols), protected_idx)
            else:
                selector_spaces = selector_spaces_from_key(selector_mode, cfg_eff.seed, len(cand_cols), protected_idx)

            if sampler_mode == "auto":
                sampler_spaces = build_sampler_spaces(cfg_eff.seed, safe_minority_train_rows)
            else:
                sampler_spaces = sampler_spaces_from_key(sampler_mode, cfg_eff.seed, safe_minority_train_rows)

            outer_splits = make_outer_splits(X, y, g, cfg_eff)

            man_rows = []
            for i, (tr, te) in enumerate(outer_splits):
                rep_i = int(i // max(1, int(cfg_eff.outer_splits)))
                fold_i = int(i % max(1, int(cfg_eff.outer_splits)))
                if metric_level_eff == "group" and g is not None and _is_group_aware(g):
                    units = pd.Series(g[te]).unique()
                    y_map = pd.DataFrame({"g": g, "y": y}).groupby("g", sort=False)["y"].first()
                    y_units = y_map.loc[units].values.astype(int)
                    man_rows.append({
                        "split_index": int(i),
                        "repeat": rep_i,
                        "fold_within_repeat": fold_i,
                        "fold": int(i),
                        "n_test_units": int(len(units)),
                        "n_test_pos": int(np.sum(y_units == 1)),
                        "n_test_neg": int(np.sum(y_units == 0)),
                        "test_unit_ids": ";".join([str(u) for u in units]),
                    })
                else:
                    y_te = y[te]
                    # Row-level OOF predictions use row indices when participants repeat.
                    if g is not None and not _is_group_aware(g):
                        test_ids = [str(x) for x in g[te]]
                    else:
                        test_ids = [str(x) for x in te]
                    man_rows.append({
                        "split_index": int(i),
                        "repeat": rep_i,
                        "fold_within_repeat": fold_i,
                        "fold": int(i),
                        "n_test_units": int(len(te)),
                        "n_test_pos": int(np.sum(y_te == 1)),
                        "n_test_neg": int(np.sum(y_te == 0)),
                        "test_unit_ids": ";".join(test_ids),
                    })
            save_dataframe_xlsx(pd.DataFrame(man_rows), os.path.join(out_dir, "outer_split_manifest.xlsx"), index=False)

            if auto_test_combos_flag:
                comb_models, sel_keys = _resolve_combo_options(
                    models, combo_models, combo_selectors, len(cand_cols)
                )
                sam_keys = combo_samplers if combo_samplers else _SAMPLER_KEYS

                auto_test_combinations(
                    X=X, y=y, groups=g, feature_names=cand_cols,
                    cfg=cfg_eff, search_cfg=search_cfg,
                    models=comb_models,
                    selector_keys=sel_keys,
                    sampler_keys=sam_keys,
                    protected_indices=protected_idx,
                    min_minority_size=safe_minority_train_rows,
                    metric_level=metric_level_eff,
                    threshold_mode=threshold_mode,
                    primary_metric=primary_metric,
                    outer_splits=outer_splits,
                    out_dir=out_dir,
                    n_boot=int(n_boot),
                    verbose=max(0, verbose - 1),
                    group_score_agg=group_score_agg,
                )

            summary_rows = []
            fold_all = []
            feat_all = []
            sel_all = []
            sam_all = []

            for mname, (est, mspace0) in models.items():
                mspace = [dict(d) for d in mspace0] if isinstance(mspace0, list) else dict(mspace0)

                per_plist = build_per_model_param_list(selector_spaces, sampler_spaces, mspace)
                per_pipe = make_pipeline_template(est)

                if verbose >= 1:
                    print(f"[Model] {mname}")

                res = nested_cv_evaluate(
                    X=X, y=y, groups=g, feature_names=cand_cols,
                    cfg=cfg_eff, search_cfg=search_cfg,
                    pipe_template=per_pipe, param_list=per_plist,
                    primary_metric=primary_metric, threshold_mode=threshold_mode, metric_level=metric_level_eff,
                    outer_splits=outer_splits, model_tag=mname, verbose=max(0, verbose - 1),
                    n_jobs_inner=search_cfg.n_jobs,
                    group_score_agg=group_score_agg,
                )

                fdf = res["fold_metrics_df"].copy()
                fold_all.append(fdf)
                feat_all.append(res["feature_freq_df"].assign(model=mname))
                sel_all.append(res["selector_counts_df"].assign(model=mname))
                sam_all.append(res["sampler_counts_df"].assign(model=mname))

                try:
                    perf_sel = (
                        fdf.groupby("best_selector", dropna=False)
                        .agg(n_folds=("auc", "size"),
                             mean_auc=("auc", "mean"),
                             mean_balanced_accuracy=("balanced_accuracy", "mean"),
                             mean_accuracy=("accuracy", "mean"),
                             mean_sensitivity=("sensitivity", "mean"),
                             mean_specificity=("specificity", "mean"))
                        .reset_index()
                        .sort_values("mean_auc", ascending=False)
                    )
                    save_dataframe_xlsx(perf_sel, os.path.join(out_dir, f"performance_by_selector_{mname}.xlsx"), index=False)

                    perf_sam = (
                        fdf.groupby("best_sampler", dropna=False)
                        .agg(n_folds=("auc", "size"),
                             mean_auc=("auc", "mean"),
                             mean_balanced_accuracy=("balanced_accuracy", "mean"),
                             mean_accuracy=("accuracy", "mean"),
                             mean_sensitivity=("sensitivity", "mean"),
                             mean_specificity=("specificity", "mean"))
                        .reset_index()
                        .sort_values("mean_auc", ascending=False)
                    )
                    save_dataframe_xlsx(perf_sam, os.path.join(out_dir, f"performance_by_sampler_{mname}.xlsx"), index=False)
                except Exception as exc:
                    raise RuntimeError("Sampler summary export failed.") from exc

                summary_rows.append(build_evaluation_summary_row(
                    identifier_fields={"model": mname},
                    fold_df=fdf,
                    res=res,
                    primary_metric=primary_metric,
                    threshold_mode=threshold_mode,
                    metric_level=metric_level_eff,
                    group_score_agg=group_score_agg,
                    n_boot=int(n_boot),
                    seed=int(cfg.seed),
                ))

                oof_df = pd.DataFrame({
                    "unit_id": res["unit_ids"],
                    "y_true": res["y_unit"],
                    "y_pred": res["oof_pred"],
                    "y_score": res["oof_score"],
                })
                save_dataframe_xlsx(oof_df, os.path.join(out_dir, f"oof_predictions_{mname}.xlsx"), index=False)

                fig = plot_roc(
                    res["y_unit"],
                    res["oof_score"],
                    title=make_roc_title(
                        model_name=mname,
                        task=task,
                        bdi_mode=bdi_mode,
                        segment_strategy=seg_tag,
                        metric_level=metric_level_eff,
                        has_multi_rows=has_multi,
                    ),
                )
                save_figure(fig, os.path.join(out_dir, f"figures/roc_{mname}"), fig_cfg)
                plt.close(fig)

                export_confusion_outputs(
                    y_true=res["y_unit"],
                    y_pred=res["oof_pred"],
                    labels=class_names,
                    out_dir=os.path.join(out_dir, "confusion_matrices"),
                    model_name=mname,
                    fig_cfg=fig_cfg,
                )

            summary_df = pd.DataFrame(summary_rows)
            rank_key, rank_fallback_key = "mean_rank (ascending)", "pooled_auc (descending)"
            summary_df = sort_summary_by_primary_metric(summary_df, primary_metric)
            save_dataframe_outputs(summary_df, out_dir, "summary_by_model", index=False)
            if fold_all:
                save_dataframe_outputs(pd.concat(fold_all, ignore_index=True), out_dir, "fold_metrics_all_models", index=False)
            if feat_all:
                save_dataframe_outputs(pd.concat(feat_all, ignore_index=True), out_dir, "feature_selection_frequency", index=False)
            if sel_all:
                save_dataframe_outputs(pd.concat(sel_all, ignore_index=True), out_dir, "selector_choice_counts", index=False)
            if sam_all:
                save_dataframe_outputs(pd.concat(sam_all, ignore_index=True), out_dir, "sampler_choice_counts", index=False)

            if summary_df.empty:
                raise RuntimeError("summary_df is empty; no model results were generated.")
            best_model = str(summary_df.iloc[0]["model"])
            with open(os.path.join(out_dir, "best_model.txt"), "w", encoding="utf-8") as f:
                f.write(best_model + "\n")
                f.write("Internal performance conditional on model selection.\n")
                f.write(f"rank_key={rank_key}\n")
                f.write(f"rank_fallback_key={rank_fallback_key}\n")
            print(f"[Best] {best_model}")


            if seg_tag == "random_sample" and run_segment_robustness and segment_runs is not None:
                rob_dir = ensure_dir(os.path.join(out_dir, "segment_robustness"))
                if segment_pick_log is not None:
                    save_dataframe_xlsx(segment_pick_log, os.path.join(rob_dir, "picked_rows.xlsx"), index=False)

                primary_ids = segment_runs[0][group_col].astype(str).values.tolist()

                est_b, mspace_b0 = models[best_model]
                mspace_b = [dict(d) for d in mspace_b0] if isinstance(mspace_b0, list) else dict(mspace_b0)
                per_plist_b = build_per_model_param_list(selector_spaces, sampler_spaces, mspace_b)
                per_pipe_b = make_pipeline_template(est_b)

                rob_workers, rob_inner_n_jobs = _outer_parallel_inner_n_jobs(search_cfg.n_jobs, len(segment_runs))
                if verbose >= 1 and rob_workers > 1 and len(segment_runs) > 1:
                    print(f"[SegmentRobustness] outer parallel workers={rob_workers}, inner_n_jobs={rob_inner_n_jobs}")

                def _run_segment_sample(k_df: Tuple[int, pd.DataFrame]) -> Dict[str, Any]:
                    k, df_k = k_df
                    df_k2 = df_k.copy()
                    lut = {str(gid): i for i, gid in enumerate(df_k2[group_col].astype(str).values)}
                    order = [lut[str(gid)] for gid in primary_ids]
                    df_k2 = df_k2.iloc[order].reset_index(drop=True)

                    Xk = df_k2[cand_cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
                    yk = df_k2[label_col].astype(int).values
                    gk = df_k2[group_col].astype(str).values
                    rob_search_cfg = SearchConfig(
                        method=search_cfg.method,
                        n_iter=search_cfg.n_iter,
                        n_jobs=int(rob_inner_n_jobs),
                        random_state=int(search_cfg.random_state),
                        error_score=search_cfg.error_score,
                    )
                    res_k = nested_cv_evaluate(
                        X=Xk, y=yk, groups=gk, feature_names=cand_cols,
                        cfg=cfg_eff, search_cfg=rob_search_cfg, pipe_template=per_pipe_b, param_list=per_plist_b,
                        primary_metric=primary_metric, threshold_mode=threshold_mode, metric_level=metric_level_eff,
                        outer_splits=outer_splits, model_tag=f"{best_model}_seg{int(k)}", verbose=0, n_jobs_inner=rob_search_cfg.n_jobs,
                        group_score_agg=group_score_agg,
                    )

                    fdf_k = res_k["fold_metrics_df"].copy()
                    fdf_k.insert(0, "run", int(k))
                    if "model" not in fdf_k.columns:
                        fdf_k.insert(1, "model", best_model)
                    row = build_evaluation_summary_row(
                        identifier_fields={"run": int(k), "model": best_model},
                        fold_df=fdf_k,
                        res=res_k,
                        primary_metric=primary_metric,
                        threshold_mode=threshold_mode,
                        metric_level=metric_level_eff,
                        group_score_agg=group_score_agg,
                        n_boot=int(n_boot),
                        seed=int(cfg.seed),
                    )
                    return {"run": int(k), "summary_row": row, "fold_df": fdf_k}

                if rob_workers > 1 and len(segment_runs) > 1:
                    rob_results = Parallel(n_jobs=rob_workers, prefer="processes")(
                        delayed(_run_segment_sample)((int(k), df_k)) for k, df_k in enumerate(segment_runs)
                    )
                else:
                    rob_results = [_run_segment_sample((int(k), df_k)) for k, df_k in enumerate(segment_runs)]

                rob_results = sorted(rob_results, key=lambda d: int(d["run"]))
                rob_rows = [d["summary_row"] for d in rob_results]
                rob_fold_rows = [d["fold_df"] for d in rob_results]

                rob_summary_df = pd.DataFrame(rob_rows).sort_values("run").reset_index(drop=True)
                save_dataframe_xlsx(rob_summary_df, os.path.join(rob_dir, "segment_robustness_summary.xlsx"), index=False)
                if rob_fold_rows:
                    save_dataframe_xlsx(pd.concat(rob_fold_rows, ignore_index=True), os.path.join(rob_dir, "segment_robustness_fold_metrics_all.xlsx"), index=False)

            if run_permutation:
                perm_dir = ensure_dir(os.path.join(out_dir, "permutation_test"))
                est_b, mspace_b0 = models[best_model]
                mspace_b = [dict(d) for d in mspace_b0] if isinstance(mspace_b0, list) else dict(mspace_b0)
                per_plist_b = build_per_model_param_list(selector_spaces, sampler_spaces, mspace_b)
                per_pipe_b = make_pipeline_template(est_b)

                perm_sum, perm_dist = permutation_test(
                    X=X, y=y, groups=g, feature_names=cand_cols,
                    cfg=cfg_eff, search_cfg=search_cfg,
                    pipe_template=per_pipe_b, param_list=per_plist_b,
                    metric_level=metric_level_eff,
                    threshold_mode=threshold_mode,
                    primary_metric=primary_metric,
                    outer_splits=outer_splits,
                    n_permutations=int(n_permutations),
                    seed=int(cfg.seed),
                    stats=perm_stats,
                    strategy=permutation_strategy,
                    verbose=max(0, verbose - 1),
                    group_score_agg=group_score_agg,
                    n_boot=int(n_boot),
                )
                if permutation_strategy == "full":
                    _adjust_candidate_tests(perm_sum, len(summary_df))
                if "model" not in perm_sum.columns:
                    perm_sum.insert(0, "model", best_model)
                if "model" not in perm_dist.columns:
                    perm_dist.insert(0, "model", best_model)

                save_dataframe_xlsx(perm_sum, os.path.join(perm_dir, "permutation_summary.xlsx"), index=False)
                save_dataframe_xlsx(perm_dist, os.path.join(perm_dir, "permutation_distribution.xlsx"), index=False)
                perm_fold_all = perm_sum.attrs.get("permutation_fold_metrics_all")
                if isinstance(perm_fold_all, pd.DataFrame) and len(perm_fold_all) > 0:
                    save_dataframe_xlsx(perm_fold_all, os.path.join(perm_dir, "permutation_fold_metrics_all.xlsx"), index=False)

                for stat in perm_stats:
                    stat_col = _normalize_permutation_stat_name(stat)
                    if stat_col not in perm_dist.columns:
                        continue
                    fig, ax = plt.subplots(figsize=(5.0, 3.5))
                    vals = perm_dist[stat_col].astype(float).values
                    vals = vals[np.isfinite(vals)]
                    ax.hist(vals, bins=30, alpha=0.8)
                    obs = float(perm_sum.iloc[0][stat_col]) if (len(perm_sum) > 0 and stat_col in perm_sum.columns) else float("nan")
                    if np.isfinite(obs):
                        ax.axvline(obs, linestyle="--", linewidth=2)
                    ax.set_title(f"Permutation dist: {stat} ({permutation_strategy})")
                    ax.set_xlabel(stat_col)
                    ax.set_ylabel("count")
                    fig.tight_layout()
                    save_figure(fig, os.path.join(perm_dir, f"perm_dist_{stat}"), FigConfig(formats=("png",), dpi=300))
                    plt.close(fig)

            scoring_name = get_scorer_name(primary_metric)

            if run_shap or run_xai_fallback_flag:
                xai_dir = ensure_dir(os.path.join(out_dir, "xai_best_model"))
                est_b, mspace_b0 = models[best_model]
                mspace_b = [dict(d) for d in mspace_b0] if isinstance(mspace_b0, list) else dict(mspace_b0)
                per_plist_b = build_per_model_param_list(selector_spaces, sampler_spaces, mspace_b)
                per_pipe_b = make_pipeline_template(est_b)

                best_fit = fit_best_pipeline_on_full_data(
                    X=X, y=y, groups=g,
                    pipe_template=per_pipe_b,
                    param_list=per_plist_b,
                    cfg=cfg_eff,
                    search_cfg=search_cfg,
                    primary_metric=primary_metric,
                    threshold_mode=threshold_mode,
                    metric_level=metric_level_eff,
                    group_score_agg=group_score_agg,
                )
                with open(os.path.join(xai_dir, "best_pipeline_repr.txt"), "w", encoding="utf-8") as f:
                    f.write(str(best_fit))

                if run_shap:
                    run_shap_analysis(best_fit, X, cand_cols, out_dir=os.path.join(xai_dir, "shap"), seed=cfg.seed)
                if run_xai_fallback_flag or (run_shap and not _HAS_SHAP):
                    run_xai_fallback(best_fit, X, y, cand_cols, out_dir=os.path.join(xai_dir, "fallback"), seed=cfg.seed, scoring=scoring_name)

            if run_ablation:
                abl_dir = ensure_dir(os.path.join(out_dir, "ablation"))
                sets = parse_ablation_sets(ablation_sets) if ablation_sets else [("ALL", ".*"), ("MSE_only", r"(?i)^MSE_"), ("CSE_only", r"(?i)^CSE_")]

                eeg_cols = [c for c in cand_cols if bdi_resolved is None or c != str(bdi_resolved)]
                ablation_tasks = []
                if bdi_mode != "bdi_only":
                    for idx_set, (name, rx) in enumerate(sets):
                        sub = select_cols_by_regex(eeg_cols, rx)
                        if not sub:
                            continue
                        if bdi_mode == "include" and bdi_resolved is not None and str(bdi_resolved) in cand_cols:
                            sub = sub + [str(bdi_resolved)]
                            prot_sub = [len(sub) - 1]
                        else:
                            prot_sub = None
                        ablation_tasks.append((int(idx_set), name, sub, prot_sub))

                abl_workers, abl_inner_n_jobs = _outer_parallel_inner_n_jobs(search_cfg.n_jobs, len(ablation_tasks))
                if verbose >= 1 and abl_workers > 1 and len(ablation_tasks) > 1:
                    print(f"[Ablation] outer parallel workers={abl_workers}, inner_n_jobs={abl_inner_n_jobs}")

                def _run_ablation_task(task_info: Tuple[int, str, List[str], Optional[List[int]]]) -> Dict[str, Any]:
                    idx_set, name, sub, prot_sub = task_info
                    Xs = df_work[sub].apply(pd.to_numeric, errors="coerce").values.astype(float)
                    ys = y.copy()
                    gs = g.copy() if g is not None else None

                    if selector_mode == "auto":
                        sel_spaces_sub = build_selector_spaces(cfg.seed, len(sub), prot_sub)
                    else:
                        sel_spaces_sub = selector_spaces_from_key(selector_mode, cfg.seed, len(sub), prot_sub)

                    est_b, mspace_b0 = models[best_model]
                    mspace_b = [dict(d) for d in mspace_b0] if isinstance(mspace_b0, list) else dict(mspace_b0)
                    per_plist_sub = build_per_model_param_list(sel_spaces_sub, sampler_spaces, mspace_b)
                    per_pipe_sub = make_pipeline_template(est_b)
                    abl_search_cfg = SearchConfig(
                        method=search_cfg.method,
                        n_iter=search_cfg.n_iter,
                        n_jobs=int(abl_inner_n_jobs),
                        random_state=int(search_cfg.random_state) + int(idx_set),
                        error_score=search_cfg.error_score,
                    )
                    res_sub = nested_cv_evaluate(
                        X=Xs, y=ys, groups=gs, feature_names=sub,
                        cfg=cfg_eff, search_cfg=abl_search_cfg, pipe_template=per_pipe_sub, param_list=per_plist_sub,
                        primary_metric=primary_metric, threshold_mode=threshold_mode, metric_level=metric_level_eff,
                        outer_splits=outer_splits, model_tag=f"{best_model}_{name}", verbose=0, n_jobs_inner=abl_search_cfg.n_jobs,
                        group_score_agg=group_score_agg,
                    )

                    fdf_sub = res_sub["fold_metrics_df"].copy()
                    fdf_sub.insert(0, "set", name)
                    fdf_sub.insert(1, "n_features_subset", int(len(sub)))
                    if "model" not in fdf_sub.columns:
                        fdf_sub.insert(2, "model", best_model)
                    row = build_evaluation_summary_row(
                        identifier_fields={"set": name, "n_features": int(len(sub)), "model": best_model},
                        fold_df=fdf_sub,
                        res=res_sub,
                        primary_metric=primary_metric,
                        threshold_mode=threshold_mode,
                        metric_level=metric_level_eff,
                        group_score_agg=group_score_agg,
                        n_boot=int(n_boot),
                        seed=int(cfg.seed) + int(idx_set),
                    )
                    return {"idx_set": int(idx_set), "summary_row": row, "fold_df": fdf_sub}

                if abl_workers > 1 and len(ablation_tasks) > 1:
                    abl_results = Parallel(n_jobs=abl_workers, prefer="processes")(
                        delayed(_run_ablation_task)(task_info) for task_info in ablation_tasks
                    )
                else:
                    abl_results = [_run_ablation_task(task_info) for task_info in ablation_tasks]

                abl_results = sorted(abl_results, key=lambda d: int(d["idx_set"]))
                rows = [d["summary_row"] for d in abl_results]
                fold_rows = [d["fold_df"] for d in abl_results]
                save_dataframe_xlsx(pd.DataFrame(rows), os.path.join(abl_dir, "ablation_summary.xlsx"), index=False)
                if fold_rows:
                    save_dataframe_xlsx(pd.concat(fold_rows, ignore_index=True), os.path.join(abl_dir, "ablation_fold_metrics_all.xlsx"), index=False)

        finally:
            sys.stdout, sys.stderr = orig_out, orig_err


def run_dataset_suite(
    *,
    df0: pd.DataFrame,
    root_out: str,
    id_col: str,
    label_col: str,
    group_col: str,
    bdi_col: Optional[str],
    tasks: List[str],
    bdi_modes: List[str],
    seeds: List[int],
    args: argparse.Namespace,
    segment_strategy_override: Optional[str] = None,
    run_segment_robustness_override: Optional[bool] = None,
) -> None:
    ensure_dir(root_out)

    models_subset = _parse_csv_list(args.models)
    combo_models = _parse_csv_list(getattr(args, "combo_models", "")) or models_subset
    combo_selectors = _parse_csv_list(getattr(args, "combo_selectors", ""))
    combo_samplers = _parse_csv_list(getattr(args, "combo_samplers", ""))
    perm_stats = [s.strip() for s in str(args.perm_stats).split(",") if s.strip()]

    fig_cfg = FigConfig(
        formats=_normalize_fig_formats(args.fig_formats),
        dpi=int(args.fig_dpi),
        font_family=str(args.fig_font_family),
        font_size=int(args.fig_font_size),
        transparent=False,
    )
    configure_matplotlib(fig_cfg)

    for seed in seeds:
        set_global_seed(seed)
        cfg = CVConfig(
            outer_splits=int(args.outer_splits),
            outer_repeats=int(args.outer_repeats),
            inner_splits=int(args.inner_splits),
            seed=int(seed),
        )
        search_cfg = SearchConfig(
            method=str(args.search),
            n_iter=int(args.n_iter),
            n_jobs=int(args.n_jobs),
            random_state=int(seed),
            error_score=float("nan"),
        )

        seed_out = ensure_dir(os.path.join(root_out, f"seed_{seed}"))

        for task in tasks:
            for bdi_mode in bdi_modes:
                if args.run_all_tasks and args.run_bdi_compare and task == "mdd_vs_converted" and bdi_mode != "drop":
                    continue
                seg = str(segment_strategy_override if segment_strategy_override is not None else args.segment_strategy)
                stage_out = ensure_dir(os.path.join(seed_out, task, bdi_mode, seg))

                run_stage(
                    df0=df0,
                    id_col=id_col,
                    label_col=label_col,
                    group_col=group_col,
                    bdi_col=bdi_col,
                    task=task,
                    bdi_mode=bdi_mode,
                    feature_regex=args.feature_regex,
                    exclude_regex=args.exclude_regex,
                    segment_strategy=seg,
                    segment_k=int(args.segment_k),
                    run_segment_robustness=bool(run_segment_robustness_override if run_segment_robustness_override is not None else args.run_segment_robustness),
                    metric_level=args.metric_level,
                    primary_metric=args.primary_metric,
                    threshold_mode=args.threshold_mode,
                    cfg=cfg,
                    search_cfg=search_cfg,
                    n_boot=int(args.n_boot),
                    enable_xgboost=bool(args.enable_xgboost),
                    run_permutation=bool(args.run_permutation),
                    n_permutations=int(args.n_permutations),
                    perm_stats=perm_stats,
                    permutation_strategy=str(args.permutation_strategy),
                    run_ablation=bool(args.run_ablation),
                    ablation_sets=str(args.ablation_sets),
                    run_shap=bool(args.run_shap),
                    run_xai_fallback_flag=bool(args.run_xai_fallback),
                    models_subset=models_subset,
                    selector_mode=str(args.selector),
                    sampler_mode=str(args.sampler),
                    auto_test_combos_flag=bool(args.auto_test_combinations),
                    combo_models=combo_models,
                    combo_selectors=combo_selectors,
                    combo_samplers=combo_samplers,
                    out_dir=stage_out,
                    fig_cfg=fig_cfg,
                    verbose=int(args.verbose),
                    group_score_agg=str(args.group_score_agg),
                )

    aggregate_across_seeds(root_out)


def aggregate_across_seeds(root_out: str) -> None:
    rows = []
    for seed_dir in sorted([d for d in os.listdir(root_out) if d.startswith("seed_")]):
        seed_path = os.path.join(root_out, seed_dir)
        if not os.path.isdir(seed_path):
            continue
        try:
            seed = int(seed_dir.replace("seed_", ""))
        except Exception:
            seed = None

        for task in os.listdir(seed_path):
            task_path = os.path.join(seed_path, task)
            if not os.path.isdir(task_path):
                continue
            for bdi_mode in os.listdir(task_path):
                bdi_path = os.path.join(task_path, bdi_mode)
                if not os.path.isdir(bdi_path):
                    continue
                for seg in os.listdir(bdi_path):
                    seg_path = os.path.join(bdi_path, seg)
                    f = os.path.join(seg_path, "summary_by_model.xlsx")
                    if os.path.exists(f):
                        df = pd.read_excel(f)
                        df["seed"] = seed
                        df["task"] = task
                        df["bdi_mode"] = bdi_mode
                        df["segment_strategy"] = seg
                        rows.append(df)

    if not rows:
        return

    all_df = pd.concat(rows, ignore_index=True)
    save_dataframe_xlsx(all_df, os.path.join(root_out, "aggregate_across_seeds.xlsx"), index=False)

    agg_dict = {}
    for col in [
        "mean_rank", "pooled_auc",
        "pooled_accuracy",
        "pooled_balanced_accuracy",
        "pooled_sensitivity",
        "pooled_specificity",
        "pooled_precision",
        "pooled_f1",
        "mean_auc",
        "mean_accuracy",
        "mean_balanced_accuracy",
        "mean_sensitivity",
        "mean_specificity",
        "mean_precision",
        "mean_f1",
        "sd_auc",
        "sd_accuracy",
        "sd_balanced_accuracy",
        "sd_sensitivity",
        "sd_specificity",
        "sd_precision",
        "sd_f1",
    ]:
        if col in all_df.columns:
            agg_dict[f"mean_{col}"] = (col, "mean")
            agg_dict[f"sd_{col}"] = (col, "std")

    if agg_dict:
        grp = all_df.groupby(["task", "bdi_mode", "segment_strategy", "model"], dropna=False)
        agg = grp.agg(**agg_dict).reset_index()
        save_dataframe_xlsx(agg, os.path.join(root_out, "aggregate_across_seeds_by_model.xlsx"), index=False)

    meta_dir = ensure_dir(os.path.join(root_out, "meta_across_seeds"))
    rel_map: Dict[str, List[Tuple[int, str]]] = {}

    for seed_dir in sorted([d for d in os.listdir(root_out) if d.startswith("seed_")]):
        seed_path = os.path.join(root_out, seed_dir)
        if not os.path.isdir(seed_path):
            continue
        try:
            seed = int(seed_dir.replace("seed_", ""))
        except Exception:
            continue
        for p in _find_all_files(seed_path, "summary_by_model.xlsx"):
            rel = os.path.relpath(p, seed_path)
            rel_map.setdefault(rel, []).append((seed, p))

    for rel, items in rel_map.items():
        dfs = []
        for s, p in sorted(items, key=lambda x: x[0]):
            try:
                d = pd.read_excel(p)
                d.insert(0, "seed", int(s))
                dfs.append(d)
            except Exception:
                continue
        if not dfs:
            continue

        seed_df = pd.concat(dfs, ignore_index=True)
        safe_tag = rel.replace(os.sep, "__").replace("/", "__").replace("\\", "__")
        save_dataframe_xlsx(seed_df, os.path.join(meta_dir, f"{safe_tag}__all_seeds.xlsx"), index=False)

        if "primary_metric" in seed_df.columns and seed_df["primary_metric"].nunique() == 1:
            pm = str(seed_df["primary_metric"].iloc[0])
        else:
            pm = "roc_auc"

        best_key = "pooled_auc" if pm == "roc_auc" else "pooled_balanced_accuracy"
        if best_key not in seed_df.columns:
            best_key = "mean_auc" if pm == "roc_auc" else "mean_balanced_accuracy"

        if "mean_rank" in seed_df.columns:
            best_key = "mean_rank"
        best_rows = []
        for s in sorted(seed_df["seed"].unique()):
            sub = sort_summary_by_primary_metric(seed_df.loc[seed_df["seed"] == s], pm)
            if len(sub) == 0:
                continue
            best_rows.append({"seed": int(s), "best_model": str(sub.iloc[0]["model"]), best_key: float(sub.iloc[0][best_key])})
        best_df = pd.DataFrame(best_rows)
        save_dataframe_xlsx(best_df, os.path.join(meta_dir, f"{safe_tag}__best_model_by_seed.xlsx"), index=False)

        metric_cols = [
            c for c in [
                "mean_rank", "pooled_auc",
                "pooled_accuracy",
                "pooled_balanced_accuracy",
                "pooled_sensitivity",
                "pooled_specificity",
                "pooled_precision",
                "pooled_f1",
                "mean_auc",
                "mean_accuracy",
                "mean_balanced_accuracy",
                "mean_sensitivity",
                "mean_specificity",
                "mean_precision",
                "mean_f1",
                "sd_auc",
                "sd_accuracy",
                "sd_balanced_accuracy",
                "sd_sensitivity",
                "sd_specificity",
                "sd_precision",
                "sd_f1",
            ] if c in seed_df.columns
        ]

        agg_rows = []
        for m in sorted(seed_df["model"].unique()):
            sub = seed_df.loc[seed_df["model"] == m]
            row: Dict[str, Any] = {"model": m, "n_seeds": int(sub["seed"].nunique()), "best_key": best_key}
            for c in metric_cols:
                vals = sub[c].astype(float).values
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    row[f"{c}_mean_over_seeds"] = np.nan
                    row[f"{c}_sd_over_seeds"] = np.nan
                    row[f"{c}_q025_over_seeds"] = np.nan
                    row[f"{c}_q975_over_seeds"] = np.nan
                    row[f"{c}_t95_low_over_seeds"] = np.nan
                    row[f"{c}_t95_high_over_seeds"] = np.nan
                    row[f"{c}_n_valid_seeds"] = 0
                else:
                    mean_v, sd_v, ci_low, ci_high, n_valid = _t_based_seed_interval(vals, alpha=0.05)
                    row[f"{c}_mean_over_seeds"] = mean_v
                    row[f"{c}_sd_over_seeds"] = sd_v
                    row[f"{c}_q025_over_seeds"] = float(np.percentile(vals, 2.5))
                    row[f"{c}_q975_over_seeds"] = float(np.percentile(vals, 97.5))
                    row[f"{c}_t95_low_over_seeds"] = ci_low
                    row[f"{c}_t95_high_over_seeds"] = ci_high
                    row[f"{c}_n_valid_seeds"] = int(n_valid)

            row["ci_metric"] = best_key
            row["ci_method"] = "t_based_95_over_seeds"
            row["ci_low"] = row.get(f"{best_key}_t95_low_over_seeds", np.nan)
            row["ci_high"] = row.get(f"{best_key}_t95_high_over_seeds", np.nan)
            agg_rows.append(row)

        if agg_rows:
            meta_summary_df = pd.DataFrame(agg_rows).sort_values(f"{best_key}_mean_over_seeds", ascending=(best_key == "mean_rank"))
            save_dataframe_xlsx(meta_summary_df, os.path.join(meta_dir, f"{safe_tag}__meta_summary_by_model.xlsx"), index=False)

        if len(best_df) > 0:
            freq_df = best_df["best_model"].value_counts().reset_index()
            freq_df.columns = ["model", "best_count"]
            save_dataframe_xlsx(freq_df, os.path.join(meta_dir, f"{safe_tag}__best_model_frequency.xlsx"), index=False)

def _parse_csv_list(s: Optional[str]) -> Optional[List[str]]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_int_list_csv(s: str) -> List[int]:
    s = str(s).strip()
    if not s:
        return [42]
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _segment_root_dir_name(segment_strategy: str) -> str:
    seg = str(segment_strategy).lower().strip()
    if seg == "none":
        return "segments_all"
    if seg == "random_sample":
        return "segments_random"
    if seg == "aggregate_mean":
        return "segments_aggregate_mean"
    if seg == "aggregate_median":
        return "segments_aggregate_median"
    return f"segments_{seg}"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Leakage-controlled nested cross-validation pipeline for EEG entropy features.")

    p.add_argument("--input", default="", help="Single input file for one dataset mode (subject-level or segment-level).")
    p.add_argument("--subject_input", default="", help="Optional subject-level primary file (e.g., subject_features.xlsx).")
    p.add_argument("--segment_input", default="", help="Optional segment-level file (e.g., segment_features.xlsx).")
    p.add_argument("--sheet", default=None)
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--validate_subject_segment_alignment", action="store_true", help="If both subject_input and segment_input are provided, compare subject table against segment-median reconstruction.")

    p.add_argument("--id_col", default="0")
    p.add_argument("--label_col", default="1")
    p.add_argument("--group_col", default=None, help="Grouping key, defaults to --id_col.")
    p.add_argument("--bdi_col", default=None)

    p.add_argument("--task", default="mdd_vs_bd_spectrum",
                   choices=["mdd_vs_bd_spectrum", "mdd_vs_spectrum", "mdd_vs_converted", "mdd_vs_diagnosed"])
    p.add_argument("--run_all_tasks", action="store_true")

    p.add_argument("--bdi_mode", default="drop", choices=["drop", "include", "bdi_only"])
    p.add_argument("--run_bdi_compare", action="store_true")

    p.add_argument("--feature_regex", default=None)
    p.add_argument("--exclude_regex", default=None)

    p.add_argument("--segment_strategy", default="none",
                   choices=["none", "aggregate_mean", "aggregate_median", "random_sample"])
    p.add_argument("--segment_k", type=int, default=10)
    p.add_argument("--run_segment_robustness", action="store_true")
    p.add_argument("--run_bundle_when_both_inputs", action="store_true", help="When both subject_input and segment_input are given, run subject primary + segment all + segment random robustness in one execution.")

    p.add_argument("--metric_level", default="auto", choices=["auto", "row", "group"])
    p.add_argument("--group_score_agg", default="mean", choices=["mean", "median"])
    p.add_argument("--primary_metric", default="roc_auc", choices=["balanced_accuracy", "roc_auc"])
    p.add_argument("--threshold_mode", default="youden", choices=["default", "youden"])

    p.add_argument("--outer_splits", type=int, default=5)
    p.add_argument("--outer_repeats", type=int, default=2)
    p.add_argument("--inner_splits", type=int, default=4)
    p.add_argument("--seeds", default="42")

    p.add_argument("--search", default="random", choices=["grid", "random"])
    p.add_argument("--n_iter", type=int, default=30)
    p.add_argument("--n_jobs", type=int, default=1)
    p.add_argument("--enable_xgboost", action="store_true")

    p.add_argument("--n_boot", type=int, default=2000)

    p.add_argument("--run_permutation", action="store_true")
    p.add_argument("--n_permutations", type=int, default=200)
    p.add_argument("--perm_stats", default="pooled_auc,balanced_accuracy,accuracy")
    p.add_argument("--permutation_strategy", default="full", choices=["full", "fixed"])

    p.add_argument("--run_ablation", action="store_true")
    p.add_argument("--ablation_sets", default="")

    p.add_argument("--run_shap", action="store_true")
    p.add_argument("--run_xai_fallback", action="store_true")

    p.add_argument("--models", default="SVM_RBF,SVM_LinearSVC,LogReg_L1L2,RidgeClassifier,LDA,RandomForest,MLP", help="Comma-separated model names. Empty enables all available families.")
    p.add_argument("--selector", default="auto", help=f"auto or one of: {','.join(_SELECTOR_KEYS)}")
    p.add_argument("--sampler", default="auto", help=f"auto or one of: {','.join(_SAMPLER_KEYS)}")

    p.add_argument("--auto_test_combinations", action="store_true")
    p.add_argument("--combo_models", default="", help="Comma-separated subset of models for combo test.")
    p.add_argument("--combo_selectors", default="", help="Comma-separated selector keys for combo test.")
    p.add_argument("--combo_samplers", default="", help="Comma-separated sampler keys for combo test.")

    p.add_argument("--fig_formats", default="tiff")
    p.add_argument("--fig_dpi", type=int, default=600)
    p.add_argument("--fig_font_family", default="Times New Roman")
    p.add_argument("--fig_font_size", type=int, default=10)

    p.add_argument("--verbose", type=int, default=1)
    return p


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)

    input_single = str(args.input).strip()
    subject_input = str(getattr(args, "subject_input", "")).strip()
    segment_input = str(getattr(args, "segment_input", "")).strip()

    if input_single and (subject_input or segment_input):
        raise ValueError("Use --input alone or the paired subject/segment arguments.")
    if not args.group_col:
        args.group_col = args.id_col
    if args.segment_k < 1:
        raise ValueError("segment_k must be positive.")
    if not any([input_single, subject_input, segment_input]):
        raise ValueError("Provide at least one of --input, --subject_input, or --segment_input.")

    tasks = ["mdd_vs_bd_spectrum", "mdd_vs_converted", "mdd_vs_diagnosed"] if args.run_all_tasks else [args.task]
    bdi_modes = ["drop", "include", "bdi_only"] if args.run_bdi_compare else [args.bdi_mode]
    seeds = _parse_int_list_csv(args.seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Specify at least one unique seed, without duplicates.")
    if os.path.exists(args.output_dir) and os.listdir(args.output_dir):
        raise FileExistsError("Choose an empty output directory for this analysis.")

    if subject_input or segment_input:
        df_subject = None
        df_segment = None
        id_col_subject = label_col_subject = group_col_subject = None
        id_col_segment = label_col_segment = group_col_segment = None
        bdi_col_subject = None
        bdi_col_segment = None

        if subject_input:
            df_subject = read_table(subject_input, sheet=args.sheet)
            id_col_subject = parse_col_spec(args.id_col, df_subject)
            label_col_subject = parse_col_spec(args.label_col, df_subject)
            group_col_subject = parse_col_spec(args.group_col, df_subject)
            if args.bdi_col is not None and str(args.bdi_col).strip() != "":
                bdi_col_subject = parse_col_spec(args.bdi_col, df_subject)

        if segment_input:
            df_segment = read_table(segment_input, sheet=args.sheet)
            id_col_segment = parse_col_spec(args.id_col, df_segment)
            label_col_segment = parse_col_spec(args.label_col, df_segment)
            group_col_segment = parse_col_spec(args.group_col, df_segment)
            if args.bdi_col is not None and str(args.bdi_col).strip() != "":
                bdi_col_segment = parse_col_spec(args.bdi_col, df_segment)

        bundle_mode = bool(df_subject is not None and df_segment is not None and args.run_bundle_when_both_inputs)

        if df_subject is not None and df_segment is not None and bool(args.validate_subject_segment_alignment or bundle_mode):
            validate_primary_vs_segment_files(
                df_primary=df_subject,
                df_segment=df_segment,
                id_col=id_col_subject,
                label_col=label_col_subject,
                bdi_col=(bdi_col_subject if bdi_col_subject is not None else bdi_col_segment),
                out_dir=os.path.join(args.output_dir, "input_alignment_validation"),
                strict=True,
            )

        if bundle_mode:
            run_dataset_suite(
                df0=df_subject,
                root_out=os.path.join(args.output_dir, "primary_subject"),
                id_col=id_col_subject,
                label_col=label_col_subject,
                group_col=group_col_subject,
                bdi_col=bdi_col_subject,
                tasks=tasks,
                bdi_modes=bdi_modes,
                seeds=seeds,
                args=args,
                segment_strategy_override="none",
                run_segment_robustness_override=False,
            )

            run_dataset_suite(
                df0=df_segment,
                root_out=os.path.join(args.output_dir, "segments_all"),
                id_col=id_col_segment,
                label_col=label_col_segment,
                group_col=group_col_segment,
                bdi_col=bdi_col_segment,
                tasks=tasks,
                bdi_modes=bdi_modes,
                seeds=seeds,
                args=args,
                segment_strategy_override="none",
                run_segment_robustness_override=False,
            )

            run_dataset_suite(
                df0=df_segment,
                root_out=os.path.join(args.output_dir, "segments_random"),
                id_col=id_col_segment,
                label_col=label_col_segment,
                group_col=group_col_segment,
                bdi_col=bdi_col_segment,
                tasks=tasks,
                bdi_modes=bdi_modes,
                seeds=seeds,
                args=args,
                segment_strategy_override="random_sample",
                run_segment_robustness_override=True,
            )
            return 0

        if df_subject is not None:
            run_dataset_suite(
                df0=df_subject,
                root_out=os.path.join(args.output_dir, "primary_subject"),
                id_col=id_col_subject,
                label_col=label_col_subject,
                group_col=group_col_subject,
                bdi_col=bdi_col_subject,
                tasks=tasks,
                bdi_modes=bdi_modes,
                seeds=seeds,
                args=args,
                segment_strategy_override="none",
                run_segment_robustness_override=False,
            )

        if df_segment is not None:
            seg_override = str(args.segment_strategy)
            seg_root = _segment_root_dir_name(seg_override)
            run_dataset_suite(
                df0=df_segment,
                root_out=os.path.join(args.output_dir, seg_root),
                id_col=id_col_segment,
                label_col=label_col_segment,
                group_col=group_col_segment,
                bdi_col=bdi_col_segment,
                tasks=tasks,
                bdi_modes=bdi_modes,
                seeds=seeds,
                args=args,
                segment_strategy_override=seg_override,
                run_segment_robustness_override=bool(args.run_segment_robustness and str(seg_override).lower().strip() == "random_sample"),
            )
        return 0

    df0 = read_table(input_single, sheet=args.sheet)
    id_col = parse_col_spec(args.id_col, df0)
    label_col = parse_col_spec(args.label_col, df0)
    group_col = parse_col_spec(args.group_col, df0)

    bdi_col = None
    if args.bdi_col is not None and str(args.bdi_col).strip() != "":
        bdi_col = parse_col_spec(args.bdi_col, df0)

    run_dataset_suite(
        df0=df0,
        root_out=args.output_dir,
        id_col=id_col,
        label_col=label_col,
        group_col=group_col,
        bdi_col=bdi_col,
        tasks=tasks,
        bdi_modes=bdi_modes,
        seeds=seeds,
        args=args,
        segment_strategy_override=None,
        run_segment_robustness_override=None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
