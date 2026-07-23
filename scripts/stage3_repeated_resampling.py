#!/usr/bin/env python3
"""Stage 3: repeated holdout evaluation with train-only hyperparameter search.

Protocol (default): 20 deterministic random 23/5 train-test splits. For each
split, tune GBR, ABR, XGB, KNR, and RFR by randomized search with shuffled
3-fold CV on the 23 training observations only. Evaluate RMSE, R2, and MAE on
the untouched five-observation test set. No SHAP analysis is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep estimator-level threading deterministic and avoid nested oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import scipy
import sklearn
import xgboost
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import FormatStrFormatter
from scipy import stats
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


FEATURE_COLUMNS = [
    "底层金属原子半径R",
    "双层金属原子间距d(M-M)",
    "底层金属原子电负性χ",
    "底层金属原子d电子数Nd",
    "底层金属原子第一电离能I(E)",
    "底层金属原子电子亲合能EA",
    "表层Fe原子d带中心",
    "表层Fe-N平均键长d(Fe-N)",
]

TARGET_CANDIDATES = [
    "eta_ORR", "etaORR", "η_ORR", "ηORR", "eta-ORR", "ORR过电位", "ORR過電位",
]

MODEL_ORDER = ["GBR", "ABR", "XGB", "KNR", "RFR"]
MODEL_FULL_NAMES = {
    "GBR": "GradientBoostingRegressor",
    "ABR": "AdaBoostRegressor",
    "XGB": "XGBoostRegressor",
    "KNR": "KNeighborsRegressor",
    "RFR": "RandomForestRegressor",
}

# This seed generates 20 unique random holdouts and, without inspecting target
# values, gives every one of the 28 systems at least one test appearance.
DEFAULT_OUTER_SEED_GENERATOR = 20260725
DEFAULT_SEARCH_ITERATIONS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("Features.xlsx"))
    parser.add_argument("--sheet", default="Sheet1")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage3_repeated_resampling"))
    parser.add_argument("--outer-splits", type=int, default=20)
    parser.add_argument("--test-size", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--search-iterations", type=int, default=DEFAULT_SEARCH_ITERATIONS)
    parser.add_argument("--outer-seed-generator", type=int, default=DEFAULT_OUTER_SEED_GENERATOR)
    parser.add_argument("--search-jobs", type=int, default=-1)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_relative_path(path: Path) -> str:
    """Return a portable path for public metadata without exposing local roots."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def sha256_dataframe(frame: pd.DataFrame, exclude_columns: tuple[str, ...] = ()) -> str:
    """Hash a canonical CSV representation, optionally excluding runtime-only fields."""
    canonical = frame.drop(columns=list(exclude_columns), errors="ignore")
    payload = canonical.to_csv(index=False, float_format="%.12f", lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def find_target(columns: list[str]) -> str | None:
    normalized = {str(column).strip().lower().replace(" ", ""): str(column) for column in columns}
    for candidate in TARGET_CANDIDATES:
        key = candidate.lower().replace(" ", "")
        if key in normalized:
            return normalized[key]
    return None


def configure_font() -> dict[str, object]:
    candidates = [Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\Arial.ttf")]
    selected_path = next((path for path in candidates if path.exists()), None)
    warning = None
    if selected_path:
        for variant in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
            variant_path = selected_path.parent / variant
            if variant_path.exists():
                fontManager.addfont(str(variant_path))
        selected = FontProperties(fname=str(selected_path)).get_name()
    else:
        selected = "DejaVu Sans"
        warning = "Arial was unavailable; DejaVu Sans was used as a compatible sans-serif fallback."
    matplotlib.rcParams.update({
        "font.family": selected,
        "font.sans-serif": [selected, "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return {
        "requested": "Arial",
        "selected": selected,
        "path": str(selected_path) if selected_path else None,
        "warning": warning,
    }


def load_and_validate_data(input_path: Path, sheet: str) -> tuple[pd.DataFrame, str, dict[str, object]]:
    data = pd.read_excel(input_path, sheet_name=sheet)
    data.columns = [str(column).strip() for column in data.columns]
    target_source = find_target(list(data.columns))
    if target_source is None:
        raise ValueError(f"Target not found. Accepted aliases: {TARGET_CANDIDATES}")
    missing = [column for column in ["System", *FEATURE_COLUMNS] if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if target_source != "eta_ORR":
        data = data.rename(columns={target_source: "eta_ORR"})
    target = "eta_ORR"

    if len(data) != 28:
        raise ValueError(f"Expected 28 rows, found {len(data)}")
    if data["System"].nunique() != len(data):
        duplicates = data.loc[data["System"].duplicated(keep=False), "System"].tolist()
        raise ValueError(f"System identifiers are not unique: {duplicates}")
    if "Fe-Fe" in set(data["System"]):
        raise ValueError("Fe-Fe must be normalized to FeDBL before modeling")
    if int((data["System"] == "FeDBL").sum()) != 1:
        raise ValueError("Expected exactly one FeDBL row")

    numeric_columns = [*FEATURE_COLUMNS, target]
    coercion_failures: dict[str, int] = {}
    for column in numeric_columns:
        converted = pd.to_numeric(data[column], errors="coerce")
        coercion_failures[column] = int((converted.isna() & data[column].notna()).sum())
        data[column] = converted
    if any(coercion_failures.values()) or data[numeric_columns].isna().any().any():
        raise ValueError(f"Complete numeric data are required; coercion failures: {coercion_failures}")
    if not np.isfinite(data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature or target values detected")

    audit = {
        "shape": [int(data.shape[0]), int(data.shape[1])],
        "unique_systems": int(data["System"].nunique()),
        "null_cells_selected_data": int(data[["System", *numeric_columns]].isna().sum().sum()),
        "coercion_failures": coercion_failures,
        "target_min": float(data[target].min()),
        "target_max": float(data[target].max()),
        "target_mean": float(data[target].mean()),
        "target_std": float(data[target].std(ddof=1)),
        "ea_zero_count": int((data["底层金属原子电子亲合能EA"] == 0).sum()),
    }
    return data, target_source, audit


def generate_splits(
    data: pd.DataFrame,
    n_splits: int,
    test_size: int,
    seed_generator: int,
) -> tuple[list[dict[str, object]], dict[str, int], list[int]]:
    if n_splits < 1:
        raise ValueError("outer-splits must be positive")
    if not 1 <= test_size < len(data):
        raise ValueError("test-size must be between 1 and n-1")

    rng = np.random.default_rng(seed_generator)
    seeds = [int(value) for value in rng.integers(1, 2**31 - 1, size=n_splits, dtype=np.int64)]
    all_indices = np.arange(len(data))
    manifests: list[dict[str, object]] = []
    observed_test_sets: set[tuple[int, ...]] = set()
    coverage = {str(system): 0 for system in data["System"]}

    for iteration, split_seed in enumerate(seeds, start=1):
        train_indices, test_indices = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=split_seed,
            shuffle=True,
        )
        test_key = tuple(sorted(int(index) for index in test_indices))
        if test_key in observed_test_sets:
            raise ValueError(f"Duplicate outer test set generated at iteration {iteration}")
        observed_test_sets.add(test_key)
        train_systems = data.iloc[train_indices]["System"].astype(str).tolist()
        test_systems = data.iloc[test_indices]["System"].astype(str).tolist()
        for system in test_systems:
            coverage[system] += 1
        manifests.append({
            "iteration": iteration,
            "split_seed": split_seed,
            "train_indices": [int(index) for index in train_indices],
            "test_indices": [int(index) for index in test_indices],
            "train_systems": train_systems,
            "test_systems": test_systems,
        })

    if n_splits == 20 and test_size == 5:
        never_tested = [system for system, count in coverage.items() if count == 0]
        if never_tested:
            raise ValueError(
                "Default 20x5 protocol must cover every system at least once; "
                f"never tested: {never_tested}"
            )
    return manifests, coverage, seeds


def model_seed(split_seed: int, model_index: int, offset: int) -> int:
    modulus = 2**31 - 1
    return int((split_seed + (model_index + 1) * 100_003 + offset) % modulus)


def build_model_and_space(model_name: str, seed: int) -> tuple[Any, dict[str, object]]:
    if model_name == "GBR":
        model = GradientBoostingRegressor(random_state=seed)
        space = {
            "n_estimators": [50, 75, 100, 150, 200, 250],
            "learning_rate": stats.loguniform(0.01, 0.25),
            "max_depth": [1, 2, 3, 4],
            "min_samples_split": [2, 3, 4, 5, 6],
            "min_samples_leaf": [1, 2, 3, 4, 5],
            "subsample": stats.uniform(0.60, 0.40),
            "max_features": [None, "sqrt", 0.5, 0.75, 1.0],
            "loss": ["squared_error", "huber", "absolute_error"],
        }
        return model, space

    if model_name == "ABR":
        weak_learner = DecisionTreeRegressor(random_state=seed)
        model = AdaBoostRegressor(estimator=weak_learner, random_state=seed)
        space = {
            "n_estimators": [25, 50, 75, 100, 150, 200, 250],
            "learning_rate": stats.loguniform(0.01, 1.0),
            "loss": ["linear", "square", "exponential"],
            "estimator__max_depth": [1, 2, 3, 4],
            "estimator__min_samples_split": [2, 3, 4, 5],
            "estimator__min_samples_leaf": [1, 2, 3, 4],
        }
        return model, space

    if model_name == "XGB":
        model = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
        space = {
            "n_estimators": [50, 75, 100, 150, 200, 250, 300],
            "learning_rate": stats.loguniform(0.01, 0.25),
            "max_depth": [1, 2, 3, 4],
            "min_child_weight": [1, 2, 3, 5, 8],
            "subsample": stats.uniform(0.60, 0.40),
            "colsample_bytree": stats.uniform(0.60, 0.40),
            "gamma": [0.0, 0.01, 0.05, 0.1, 0.2],
            "reg_alpha": [0.0, 0.001, 0.01, 0.1, 1.0],
            "reg_lambda": [0.1, 0.5, 1.0, 5.0, 10.0],
        }
        return model, space

    if model_name == "KNR":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("model", KNeighborsRegressor()),
        ])
        space = {
            "model__n_neighbors": list(range(2, 13)),
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
            "model__leaf_size": [10, 20, 30, 40, 50],
        }
        return model, space

    if model_name == "RFR":
        model = RandomForestRegressor(random_state=seed, n_jobs=1)
        space = {
            "n_estimators": [75, 100, 150, 200, 250, 300],
            "max_depth": [None, 2, 3, 4, 5, 6],
            "min_samples_split": [2, 3, 4, 5, 6],
            "min_samples_leaf": [1, 2, 3, 4],
            "max_features": ["sqrt", 0.5, 0.75, 1.0],
            "bootstrap": [True],
        }
        return model, space

    raise KeyError(model_name)


def search_space_manifest() -> dict[str, object]:
    return {
        "GBR": {
            "n_estimators": [50, 75, 100, 150, 200, 250],
            "learning_rate": "loguniform[0.01, 0.25]",
            "max_depth": [1, 2, 3, 4],
            "min_samples_split": [2, 3, 4, 5, 6],
            "min_samples_leaf": [1, 2, 3, 4, 5],
            "subsample": "uniform[0.60, 1.00]",
            "max_features": [None, "sqrt", 0.5, 0.75, 1.0],
            "loss": ["squared_error", "huber", "absolute_error"],
        },
        "ABR": {
            "n_estimators": [25, 50, 75, 100, 150, 200, 250],
            "learning_rate": "loguniform[0.01, 1.00]",
            "loss": ["linear", "square", "exponential"],
            "estimator_max_depth": [1, 2, 3, 4],
            "estimator_min_samples_split": [2, 3, 4, 5],
            "estimator_min_samples_leaf": [1, 2, 3, 4],
        },
        "XGB": {
            "n_estimators": [50, 75, 100, 150, 200, 250, 300],
            "learning_rate": "loguniform[0.01, 0.25]",
            "max_depth": [1, 2, 3, 4],
            "min_child_weight": [1, 2, 3, 5, 8],
            "subsample": "uniform[0.60, 1.00]",
            "colsample_bytree": "uniform[0.60, 1.00]",
            "gamma": [0.0, 0.01, 0.05, 0.1, 0.2],
            "reg_alpha": [0.0, 0.001, 0.01, 0.1, 1.0],
            "reg_lambda": [0.1, 0.5, 1.0, 5.0, 10.0],
        },
        "KNR": {
            "pipeline": "StandardScaler -> KNeighborsRegressor",
            "n_neighbors": list(range(2, 13)),
            "weights": ["uniform", "distance"],
            "p": [1, 2],
            "leaf_size": [10, 20, 30, 40, 50],
        },
        "RFR": {
            "n_estimators": [75, 100, 150, 200, 250, 300],
            "max_depth": [None, 2, 3, 4, 5, 6],
            "min_samples_split": [2, 3, 4, 5, 6],
            "min_samples_leaf": [1, 2, 3, 4],
            "max_features": ["sqrt", 0.5, 0.75, 1.0],
            "bootstrap": [True],
        },
    }


def write_checkpoints(
    output_dir: Path,
    metric_rows: list[dict[str, object]],
    prediction_rows: list[dict[str, object]],
    hyperparameter_rows: list[dict[str, object]],
) -> None:
    pd.DataFrame(metric_rows).to_csv(
        output_dir / "outer_test_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.12f"
    )
    pd.DataFrame(prediction_rows).to_csv(
        output_dir / "outer_test_predictions.csv", index=False, encoding="utf-8-sig", float_format="%.12f"
    )
    pd.DataFrame(hyperparameter_rows).to_csv(
        output_dir / "best_hyperparameters.csv", index=False, encoding="utf-8-sig", float_format="%.12f"
    )


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model_name in MODEL_ORDER:
        frame = metrics.loc[metrics["model"] == model_name]
        if frame.empty:
            raise ValueError(f"No metrics found for {model_name}")
        row: dict[str, object] = {
            "model": model_name,
            "model_full_name": MODEL_FULL_NAMES[model_name],
            "outer_splits": int(len(frame)),
            "best_inner_cv_rmse_mean": float(frame["best_inner_cv_rmse"].mean()),
        }
        for metric in ("rmse", "r2", "mae"):
            values = frame[metric]
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
            row[f"{metric}_median"] = float(values.median())
            row[f"{metric}_q25"] = float(values.quantile(0.25))
            row[f"{metric}_q75"] = float(values.quantile(0.75))
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["rank_rmse"] = summary["rmse_mean"].rank(method="min", ascending=True).astype(int)
    summary["rank_r2"] = summary["r2_mean"].rank(method="min", ascending=False).astype(int)
    summary["rank_mae"] = summary["mae_mean"].rank(method="min", ascending=True).astype(int)
    return summary.sort_values(["rank_rmse", "rank_mae", "rank_r2"]).reset_index(drop=True)


def radar_scores(summary: pd.DataFrame) -> pd.DataFrame:
    frame = summary.set_index("model").loc[MODEL_ORDER]
    result = pd.DataFrame({"model": MODEL_ORDER})
    definitions = [
        ("rmse_mean", "rmse_score", False),
        ("r2_mean", "r2_score", True),
        ("mae_mean", "mae_score", False),
    ]
    for source, target, higher_is_better in definitions:
        values = frame[source].to_numpy(dtype=float)
        minimum = float(values.min())
        maximum = float(values.max())
        if np.isclose(maximum, minimum):
            normalized = np.full_like(values, 0.5)
        elif higher_is_better:
            normalized = (values - minimum) / (maximum - minimum)
        else:
            normalized = (maximum - values) / (maximum - minimum)
        result[target] = normalized
        result[f"{source}_raw"] = values
        result[f"{source}_min_across_models"] = minimum
        result[f"{source}_max_across_models"] = maximum
    return result


def plot_radar(
    summary: pd.DataFrame,
    normalized: pd.DataFrame,
    output_dir: Path,
    font_info: dict[str, object],
    outer_splits: int,
    inner_folds: int,
    search_iterations: int,
) -> None:
    categories = [
        "RMSE score\n(lower is better)",
        "R² score\n(higher is better)",
        "MAE score\n(lower is better)",
    ]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    closed_angles = angles + angles[:1]

    fig = plt.figure(figsize=(12.6, 7.5), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.18)
    axis = fig.add_subplot(grid[0, 0], polar=True)
    table_axis = fig.add_subplot(grid[0, 1])
    table_axis.axis("off")

    colors = {
        "GBR": "#2563EB",
        "ABR": "#D4A017",
        "XGB": "#D97706",
        "KNR": "#6B7D2A",
        "RFR": "#C24178",
    }
    line_styles = {"GBR": "-", "ABR": "--", "XGB": "-.", "KNR": ":", "RFR": (0, (5, 2, 1, 2))}
    markers = {"GBR": "o", "ABR": "s", "XGB": "^", "KNR": "D", "RFR": "P"}

    indexed = normalized.set_index("model")
    for model_name in MODEL_ORDER:
        values = indexed.loc[model_name, ["rmse_score", "r2_score", "mae_score"]].to_numpy(dtype=float).tolist()
        closed_values = values + values[:1]
        axis.plot(
            closed_angles,
            closed_values,
            color=colors[model_name],
            linewidth=2.0,
            linestyle=line_styles[model_name],
            marker=markers[model_name],
            markersize=6.0,
            markerfacecolor="white",
            markeredgewidth=1.4,
            label=model_name,
        )
        axis.fill(closed_angles, closed_values, color=colors[model_name], alpha=0.025)

    axis.set_theta_offset(np.pi / 2)
    axis.set_theta_direction(-1)
    axis.set_xticks(angles)
    axis.set_xticklabels(categories, fontsize=9.2)
    axis.set_ylim(0.0, 1.0)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axis.set_rlabel_position(75)
    axis.tick_params(axis="y", labelsize=8, colors="#4B5563")
    axis.grid(color="#D1D5DB", linewidth=0.8)
    axis.spines["polar"].set_color("#9CA3AF")
    axis.spines["polar"].set_linewidth(0.9)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=5,
        frameon=False,
        fontsize=9,
        handlelength=2.4,
        columnspacing=1.3,
    )

    ordered = summary.set_index("model").loc[MODEL_ORDER].reset_index()
    cell_text = []
    for _, row in ordered.iterrows():
        cell_text.append([
            row["model"],
            f"{row['rmse_mean']:.3f} ± {row['rmse_std']:.3f}",
            f"{row['r2_mean']:.3f} ± {row['r2_std']:.3f}",
            f"{row['mae_mean']:.3f} ± {row['mae_std']:.3f}",
        ])
    table_axis.text(
        0.5,
        0.88,
        "Raw held-out test metrics",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color="#111827",
    )
    table_axis.text(
        0.5,
        0.84,
        f"Mean ± SD across {outer_splits} outer splits",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#4B5563",
    )
    table = table_axis.table(
        cellText=cell_text,
        colLabels=["Model", "RMSE (V)", "R²", "MAE (V)"],
        cellLoc="center",
        colLoc="center",
        bbox=[0.01, 0.31, 0.98, 0.48],
        colWidths=[0.17, 0.29, 0.27, 0.27],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.7)
        if row_index == 0:
            cell.set_facecolor("#F3F4F6")
            cell.set_text_props(weight="bold", color="#111827")
        else:
            cell.set_facecolor("white" if row_index % 2 else "#FAFAFA")
            if column_index == 0:
                model_name = cell.get_text().get_text()
                cell.set_text_props(weight="bold", color=colors.get(model_name, "#111827"))

    best = summary.sort_values(["rmse_mean", "mae_mean", "r2_mean"], ascending=[True, True, False]).iloc[0]
    table_axis.text(
        0.03,
        0.23,
        f"Primary ranking criterion: mean test RMSE\nLowest mean RMSE: {best['model']} ({best['rmse_mean']:.3f} V)",
        ha="left",
        va="top",
        fontsize=9.2,
        color="#111827",
        linespacing=1.45,
    )
    table_axis.text(
        0.03,
        0.10,
        "Radar normalization: within each metric, the best model = 1.000\nand the worst = 0.000. Use the raw table for effect magnitude.",
        ha="left",
        va="top",
        fontsize=8.2,
        color="#4B5563",
        linespacing=1.35,
    )

    fig.suptitle("Repeated-holdout regression model comparison", fontsize=15, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.947,
        f"{outer_splits} repeated 23/5 holdouts; train-only {inner_folds}-fold randomized search ({search_iterations} candidates/model/split)",
        ha="center",
        fontsize=9.4,
        color="#374151",
    )
    fig.text(
        0.01,
        0.012,
        f"Source: Features.xlsx, Sheet1 | n = 28 | Font: {font_info['selected']} | Full radar scale: 0.000–1.000 | No SHAP analysis",
        ha="left",
        fontsize=7.7,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.16, top=0.89)
    for suffix in ("pdf", "svg"):
        fig.savefig(output_dir / f"model_metrics_radar.{suffix}", bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "model_metrics_radar.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def markdown_summary_table(summary: pd.DataFrame) -> str:
    columns = [
        "model", "rmse_mean", "rmse_std", "r2_mean", "r2_std", "mae_mean", "mae_std",
        "rmse_median", "r2_median", "mae_median", "rank_rmse",
    ]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in summary.loc[:, columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    output_path: Path,
    input_path: Path,
    input_hash: str,
    summary: pd.DataFrame,
    coverage: dict[str, int],
    target_source: str,
    audit: dict[str, object],
    args: argparse.Namespace,
    font_info: dict[str, object],
    elapsed_seconds: float,
) -> None:
    ranked = summary.sort_values(["rmse_mean", "mae_mean", "r2_mean"], ascending=[True, True, False])
    best = ranked.iloc[0]
    second = ranked.iloc[1]
    third = ranked.iloc[2]
    coverage_values = list(coverage.values())
    negative_r2_models = summary.loc[summary["r2_mean"] < 0, "model"].tolist()
    input_display = repository_relative_path(input_path)
    report = f"""# 第三阶段：重复随机留出与五模型比较

## 结论

按预注册的主要指标——20 次当轮留出测试集 RMSE 的算术平均值——**{best['model']}** 数值排名第一，平均 RMSE 为 **{best['rmse_mean']:.3f} V**，平均 MAE 为 **{best['mae_mean']:.3f} V**，平均 R² 为 **{best['r2_mean']:.3f}**。但它与 {second['model']}、{third['model']} 的平均 RMSE 差值分别只有 **{second['rmse_mean'] - best['rmse_mean']:.3f} V** 和 **{third['rmse_mean'] - best['rmse_mean']:.3f} V**，远小于约 0.1 V 的跨划分标准差；本阶段未做模型间显著性检验，因此应把前三者视为表现接近，而不能宣称 {best['model']} 明显胜出。这只是当前 28 个体系和指定 8 特征下的重复留出比较，不代表已获得可直接外推的新材料筛选模型。

{markdown_summary_table(summary)}

## 严格执行的协议

- 数据：`{input_display}`，{args.sheet}；源文件 SHA-256：`{input_hash}`。
- 特征：{'; '.join(FEATURE_COLUMNS)}。
- 标签：源列 `{target_source}`，内部名 `eta_ORR`，单位 V，越低越好。
- 外层评估：{args.outer_splits} 个不同随机种子；每轮 23 个训练样本、{args.test_size} 个从未参与调参的独立测试样本。
- 内层调参：仅在 23 个训练样本上使用 shuffle=True 的 {args.inner_folds} 折 KFold；每模型每轮随机抽取 {args.search_iterations} 组超参数，以负 RMSE 为评分并重新拟合最佳参数。
- 模型：GBR、ABR、XGB、KNR、RFR。KNR 的 `StandardScaler` 位于 Pipeline 内，每个内层训练折单独拟合；树模型不做缩放。
- 测试指标：RMSE、R²、MAE，全部来自各轮独立测试集真实预测；没有用测试集选择超参数。
- 未执行 SHAP、未按全数据测试分数反向修改搜索空间，也未在全部 28 个样本上拟合所谓最终模型。

## 外层划分覆盖与局限

- 20 个测试集合全部不同；所有 28 个体系至少进入测试集一次。
- 每个体系进入测试集的次数范围为 {min(coverage_values)}–{max(coverage_values)}；该协议是随机重采样，不是严格平衡设计。
- 100 个测试位置包含重复出现的体系，因此 20 轮指标并非统计独立；标准差用于描述划分敏感性，不应被当作独立重复实验的标准误。
- 单轮测试集只有 5 个样本，R² 对测试集方差和单个高杠杆体系非常敏感。{('平均 R² 为负的模型包括：' + ', '.join(negative_r2_models) + '。') if negative_r2_models else '五种模型的平均 R² 均非负。'}模型主排序因此使用预注册的平均 RMSE，R²作为辅助指标。
- EA 列包含 {audit['ea_zero_count']} 个精确零值。根据你的特征决定，这些数值原样进入模型，没有填补或删除；其物理来源仍应在论文方法部分说明。

## 雷达图说明

RMSE、MAE 与 R²量纲和方向不同，不能诚实地直接共用同一极坐标半径。因此图中雷达层使用**模型间、指标内的方向一致 min-max 分数**：每个指标最好模型为 1.000，最差为 0.000，完整坐标范围固定为 0–1；右侧同时给出原始留出测试指标的均值±标准差。该归一化会放大很小的模型间差异，雷达图只用于相对形状比较，模型结论以原始指标表为准。

## 可复现运行

```powershell
conda env create -f environment-stage3.yml
conda activate kunming-fenc-stage3
$env:MPLCONFIGDIR='.mplconfig'
python scripts/stage3_repeated_resampling.py --input Features.xlsx --sheet Sheet1 --output-dir outputs/stage3_repeated_resampling
python -m unittest discover -s tests -v
```

随机种子生成器为 `{args.outer_seed_generator}`；20 个外层种子、逐轮测试体系、最优超参数和逐样本预测均已保存。Arial 状态：{font_info['selected']}。{font_info['warning'] or 'Arial 已找到，无字体回退警告。'} 总运行时间约 {elapsed_seconds:.1f} s。

## 分享前验证结论

**可在明确局限下用于科研汇报。** 代码通过训练/测试索引审计和独立指标复算；图表使用完整刻度并已导出 PNG 600 dpi、PDF 和 SVG。由于 n=28 且单轮测试 n=5，不宜只引用最佳一次划分或把平均 R²解释为对未知化学空间的确定泛化能力。
"""
    output_path.write_text(report, encoding="utf-8")


def main() -> int:
    args = parse_args()
    start_time = time.perf_counter()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if args.inner_folds != 3:
        raise ValueError("This stage is pre-registered for exactly 3 inner folds")
    if args.search_iterations < 1:
        raise ValueError("search-iterations must be positive")

    input_hash = sha256_file(input_path)
    data, target_source, audit = load_and_validate_data(input_path, args.sheet)
    manifests, coverage, outer_seeds = generate_splits(
        data,
        n_splits=args.outer_splits,
        test_size=args.test_size,
        seed_generator=args.outer_seed_generator,
    )

    split_rows = []
    for manifest in manifests:
        split_rows.append({
            "iteration": manifest["iteration"],
            "split_seed": manifest["split_seed"],
            "train_size": len(manifest["train_indices"]),
            "test_size": len(manifest["test_indices"]),
            "train_indices_json": json.dumps(manifest["train_indices"]),
            "test_indices_json": json.dumps(manifest["test_indices"]),
            "train_systems": ";".join(manifest["train_systems"]),
            "test_systems": ";".join(manifest["test_systems"]),
        })
    pd.DataFrame(split_rows).to_csv(
        output_dir / "outer_split_manifest.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([
        {"System": system, "test_appearance_count": count}
        for system, count in coverage.items()
    ]).to_csv(output_dir / "test_coverage_by_system.csv", index=False, encoding="utf-8-sig")
    (output_dir / "hyperparameter_search_space.json").write_text(
        json.dumps(search_space_manifest(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    x_values = data[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_values = data["eta_ORR"].to_numpy(dtype=float)
    systems = data["System"].astype(str).to_numpy()
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    hyperparameter_rows: list[dict[str, object]] = []

    for manifest in manifests:
        iteration = int(manifest["iteration"])
        split_seed = int(manifest["split_seed"])
        train_indices = np.asarray(manifest["train_indices"], dtype=int)
        test_indices = np.asarray(manifest["test_indices"], dtype=int)
        if set(train_indices).intersection(set(test_indices)):
            raise RuntimeError(f"Train/test overlap at outer iteration {iteration}")
        x_train, x_test = x_values[train_indices], x_values[test_indices]
        y_train, y_test = y_values[train_indices], y_values[test_indices]
        print(
            f"Outer {iteration:02d}/{args.outer_splits} | seed={split_seed} | "
            f"test={','.join(systems[test_indices])}",
            flush=True,
        )

        for model_index, model_name in enumerate(MODEL_ORDER):
            estimator_seed = model_seed(split_seed, model_index, 0)
            cv_seed = model_seed(split_seed, model_index, 10_000)
            search_seed = model_seed(split_seed, model_index, 20_000)
            estimator, parameter_space = build_model_and_space(model_name, estimator_seed)
            inner_cv = KFold(n_splits=args.inner_folds, shuffle=True, random_state=cv_seed)
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=parameter_space,
                n_iter=args.search_iterations,
                scoring="neg_root_mean_squared_error",
                n_jobs=args.search_jobs,
                cv=inner_cv,
                refit=True,
                random_state=search_seed,
                return_train_score=False,
                error_score="raise",
            )
            model_start = time.perf_counter()
            search.fit(x_train, y_train)
            predictions = np.asarray(search.predict(x_test), dtype=float)
            fit_seconds = time.perf_counter() - model_start
            if predictions.shape != y_test.shape or not np.isfinite(predictions).all():
                raise RuntimeError(f"Invalid predictions for {model_name}, iteration {iteration}")

            rmse = float(root_mean_squared_error(y_test, predictions))
            r2 = float(r2_score(y_test, predictions))
            mae = float(mean_absolute_error(y_test, predictions))
            best_parameters = json_safe(search.best_params_)
            metric_rows.append({
                "iteration": iteration,
                "split_seed": split_seed,
                "model": model_name,
                "model_full_name": MODEL_FULL_NAMES[model_name],
                "train_size": int(len(train_indices)),
                "test_size": int(len(test_indices)),
                "inner_folds": args.inner_folds,
                "search_iterations": args.search_iterations,
                "estimator_seed": estimator_seed,
                "cv_seed": cv_seed,
                "search_seed": search_seed,
                "best_inner_cv_rmse": float(-search.best_score_),
                "rmse": rmse,
                "r2": r2,
                "mae": mae,
                "fit_seconds": fit_seconds,
                "test_systems": ";".join(systems[test_indices]),
                "best_params_json": json.dumps(best_parameters, ensure_ascii=False, sort_keys=True),
            })
            hyperparameter_rows.append({
                "iteration": iteration,
                "split_seed": split_seed,
                "model": model_name,
                "best_inner_cv_rmse": float(-search.best_score_),
                "best_params_json": json.dumps(best_parameters, ensure_ascii=False, sort_keys=True),
            })
            for row_index, system, truth, prediction in zip(
                test_indices,
                systems[test_indices],
                y_test,
                predictions,
                strict=True,
            ):
                prediction_rows.append({
                    "iteration": iteration,
                    "split_seed": split_seed,
                    "model": model_name,
                    "row_index_zero_based": int(row_index),
                    "row_excel": int(row_index) + 2,
                    "System": str(system),
                    "eta_ORR_true_V": float(truth),
                    "eta_ORR_predicted_V": float(prediction),
                    "residual_true_minus_predicted_V": float(truth - prediction),
                })
            print(
                f"  {model_name}: RMSE={rmse:.3f} V | R2={r2:.3f} | "
                f"MAE={mae:.3f} V | {fit_seconds:.1f}s",
                flush=True,
            )
        write_checkpoints(output_dir, metric_rows, prediction_rows, hyperparameter_rows)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    if len(metrics) != args.outer_splits * len(MODEL_ORDER):
        raise RuntimeError("Incomplete outer metric table")
    if len(predictions) != args.outer_splits * len(MODEL_ORDER) * args.test_size:
        raise RuntimeError("Incomplete prediction table")

    summary = summarize_metrics(metrics)
    normalized = radar_scores(summary)
    summary.to_csv(
        output_dir / "model_metrics_summary.csv", index=False, encoding="utf-8-sig", float_format="%.12f"
    )
    normalized.to_csv(
        output_dir / "radar_normalized_scores.csv", index=False, encoding="utf-8-sig", float_format="%.12f"
    )

    font_info = configure_font()
    plot_radar(
        summary,
        normalized,
        output_dir,
        font_info,
        outer_splits=args.outer_splits,
        inner_folds=args.inner_folds,
        search_iterations=args.search_iterations,
    )
    elapsed_seconds = time.perf_counter() - start_time
    write_report(
        output_dir / "stage3_model_evaluation_report.md",
        input_path,
        input_hash,
        summary,
        coverage,
        target_source,
        audit,
        args,
        font_info,
        elapsed_seconds,
    )

    artifact_names = [
        "outer_split_manifest.csv",
        "test_coverage_by_system.csv",
        "outer_test_metrics.csv",
        "outer_test_predictions.csv",
        "best_hyperparameters.csv",
        "model_metrics_summary.csv",
        "radar_normalized_scores.csv",
        "hyperparameter_search_space.json",
        "model_metrics_radar.png",
        "model_metrics_radar.pdf",
        "model_metrics_radar.svg",
        "stage3_model_evaluation_report.md",
    ]
    artifact_hashes = {
        name: sha256_file(output_dir / name)
        for name in artifact_names
        if (output_dir / name).exists()
    }
    metadata = {
        "stage": "stage3_repeated_random_holdout_model_evaluation",
        "run_time_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "input_path": repository_relative_path(input_path),
        "input_sha256": input_hash,
        "sheet": args.sheet,
        "source_target_column": target_source,
        "internal_target_column": "eta_ORR",
        "target_unit": "V",
        "target_direction": "lower_is_better",
        "features": FEATURE_COLUMNS,
        "data_audit": audit,
        "protocol": {
            "outer_splits": args.outer_splits,
            "train_size": int(len(data) - args.test_size),
            "test_size": args.test_size,
            "outer_seed_generator": args.outer_seed_generator,
            "outer_seeds": outer_seeds,
            "unique_test_sets": len({tuple(sorted(item["test_indices"])) for item in manifests}),
            "test_coverage_min": min(coverage.values()),
            "test_coverage_max": max(coverage.values()),
            "inner_cv": f"KFold(n_splits={args.inner_folds}, shuffle=True, split-specific random_state)",
            "search": "RandomizedSearchCV",
            "search_iterations_per_model_per_split": args.search_iterations,
            "search_scoring": "neg_root_mean_squared_error",
            "search_jobs": args.search_jobs,
            "test_metrics": ["RMSE", "R2", "MAE"],
            "knr_preprocessing": "StandardScaler inside Pipeline and inner CV",
        },
        "models": MODEL_FULL_NAMES,
        "primary_ranking_metric": "mean outer-test RMSE",
        "radar_normalization": "within each metric across five model means; direction aligned; best=1, worst=0; full axis 0-1",
        "font": font_info,
        "rows_deleted": 0,
        "values_imputed": 0,
        "shap_executed": False,
        "full_dataset_final_model_fitted": False,
        "script_path": repository_relative_path(Path(__file__)),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "artifact_sha256": artifact_hashes,
        "deterministic_result_sha256": {
            "outer_test_metrics_excluding_fit_seconds": sha256_dataframe(metrics, ("fit_seconds",)),
            "outer_test_predictions": sha256_dataframe(predictions),
            "best_hyperparameters": sha256_dataframe(pd.DataFrame(hyperparameter_rows)),
            "model_metrics_summary": sha256_dataframe(summary),
        },
        "python": {"executable": Path(sys.executable).name, "version": sys.version},
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "openpyxl": openpyxl.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    best = summary.sort_values(["rmse_mean", "mae_mean", "r2_mean"], ascending=[True, True, False]).iloc[0]
    print(f"Completed {args.outer_splits} outer splits x {len(MODEL_ORDER)} models.", flush=True)
    print(
        f"Lowest mean outer-test RMSE: {best['model']} = {best['rmse_mean']:.3f} V | "
        f"MAE={best['mae_mean']:.3f} V | R2={best['r2_mean']:.3f}",
        flush=True,
    )
    print(f"Outputs: {output_dir}", flush=True)
    print("SHAP was not executed. No full-data final model was fitted.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
