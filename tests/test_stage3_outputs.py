from __future__ import annotations

import hashlib
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Features.xlsx"
OUTPUT = ROOT / "outputs" / "stage3_repeated_resampling"

MODELS = {"GBR", "ABR", "XGB", "KNR", "RFR"}
FEATURES = [
    "底层金属原子半径R",
    "双层金属原子间距d(M-M)",
    "底层金属原子电负性χ",
    "底层金属原子d电子数Nd",
    "底层金属原子第一电离能I(E)",
    "底层金属原子电子亲合能EA",
    "表层Fe原子d带中心",
    "表层Fe-N平均键长d(Fe-N)",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Stage3OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metadata = json.loads((OUTPUT / "run_metadata.json").read_text(encoding="utf-8"))
        cls.splits = pd.read_csv(OUTPUT / "outer_split_manifest.csv")
        cls.coverage = pd.read_csv(OUTPUT / "test_coverage_by_system.csv")
        cls.metrics = pd.read_csv(OUTPUT / "outer_test_metrics.csv")
        cls.predictions = pd.read_csv(OUTPUT / "outer_test_predictions.csv")
        cls.crossfit = pd.read_csv(OUTPUT / "crossfit_system_predictions.csv")
        cls.hyperparameters = pd.read_csv(OUTPUT / "best_hyperparameters.csv")
        cls.summary = pd.read_csv(OUTPUT / "model_metrics_summary.csv")
        cls.radar = pd.read_csv(OUTPUT / "radar_normalized_scores.csv")

    def test_source_protocol_and_feature_registration(self) -> None:
        self.assertEqual(self.metadata["input_sha256"], sha256_file(SOURCE))
        self.assertEqual(self.metadata["features"], FEATURES)
        self.assertEqual(
            self.metadata["evaluation_status"],
            "exploratory redevelopment after previous outer-test results were observed",
        )
        self.assertEqual(self.metadata["source_target_column"], "ORR过电位")
        protocol = self.metadata["protocol"]
        self.assertEqual(protocol["outer_cv"], "RepeatedKFold")
        self.assertEqual(protocol["outer_folds"], 5)
        self.assertEqual(protocol["outer_repeats"], 4)
        self.assertEqual(protocol["outer_splits"], 20)
        self.assertEqual(protocol["train_size_min"], 22)
        self.assertEqual(protocol["train_size_max"], 23)
        self.assertEqual(protocol["test_size_min"], 5)
        self.assertEqual(protocol["test_size_max"], 6)
        self.assertEqual(protocol["search_iterations_per_model_per_split"], 30)
        self.assertEqual(protocol["ensemble_candidates_per_model_per_split"], 5)
        self.assertEqual(protocol["inner_cv"], "RepeatedKFold")
        self.assertEqual(protocol["inner_folds"], 3)
        self.assertEqual(protocol["inner_repeats"], 2)
        self.assertEqual(protocol["search_scoring"], "neg_root_mean_squared_error")
        self.assertEqual(
            self.metadata["source_workbook_validation"]["status"],
            "exact_match_after_target_alias_normalization",
        )

    def test_code_and_artifact_hashes_match_metadata(self) -> None:
        script = ROOT / "scripts" / "stage3_repeated_resampling.py"
        self.assertEqual(self.metadata["script_sha256"], sha256_file(script))
        for name, expected_hash in self.metadata["artifact_sha256"].items():
            self.assertEqual(expected_hash, sha256_file(OUTPUT / name), name)

    def test_public_provenance_paths_are_portable(self) -> None:
        self.assertEqual(self.metadata["input_path"], "Features.xlsx")
        self.assertEqual(
            self.metadata["script_path"],
            "scripts/stage3_repeated_resampling.py",
        )
        self.assertNotIn("\\", self.metadata["input_path"])
        report = (OUTPUT / "stage3_model_evaluation_report.md").read_text(encoding="utf-8")
        self.assertNotIn("D:\\Kunming-code", report)
        self.assertIn("$env:MPLCONFIGDIR='.mplconfig'", report)

    def test_outer_splits_are_unique_disjoint_and_cover_all_systems(self) -> None:
        self.assertEqual(len(self.splits), 20)
        self.assertEqual(set(self.splits["outer_repeat"]), {1, 2, 3, 4})
        self.assertEqual(set(self.splits["outer_fold"]), {1, 2, 3, 4, 5})
        for _, row in self.splits.iterrows():
            train_indices = set(json.loads(row["train_indices_json"]))
            test_indices = set(json.loads(row["test_indices_json"]))
            self.assertIn(len(train_indices), {22, 23})
            self.assertIn(len(test_indices), {5, 6})
            self.assertFalse(train_indices.intersection(test_indices))
            self.assertEqual(len(train_indices.union(test_indices)), 28)
        for _, repeat_frame in self.splits.groupby("outer_repeat"):
            repeated_test_indices = [
                index
                for value in repeat_frame["test_indices_json"]
                for index in json.loads(value)
            ]
            self.assertEqual(sorted(repeated_test_indices), list(range(28)))
        self.assertEqual(len(self.coverage), 28)
        self.assertTrue((self.coverage["test_appearance_count"] == 4).all())
        self.assertEqual(int(self.coverage["test_appearance_count"].sum()), 112)

    def test_expected_number_of_real_results(self) -> None:
        self.assertEqual(len(self.metrics), 100)
        self.assertEqual(len(self.predictions), 560)
        self.assertEqual(len(self.crossfit), 140)
        self.assertEqual(len(self.hyperparameters), 100)
        self.assertEqual(set(self.metrics["model"]), MODELS)
        self.assertTrue((self.metrics.groupby("model").size() == 20).all())
        prediction_counts = self.predictions.groupby(["iteration", "model"]).size()
        self.assertTrue(prediction_counts.isin([5, 6]).all())
        self.assertTrue((self.crossfit["held_out_prediction_count"] == 4).all())
        self.assertTrue((self.crossfit.groupby("model").size() == 28).all())
        self.assertFalse(self.metrics[["rmse", "r2", "mae"]].isna().any().any())
        self.assertFalse(self.predictions[["eta_ORR_true_V", "eta_ORR_predicted_V"]].isna().any().any())
        for value in self.hyperparameters["best_params_json"]:
            parsed = json.loads(value)
            self.assertIsInstance(parsed, dict)
            self.assertTrue(parsed)
        for value in self.hyperparameters["ensemble_params_json"]:
            parsed = json.loads(value)
            self.assertEqual(len(parsed), 5)
            self.assertTrue(all(isinstance(parameters, dict) and parameters for parameters in parsed))

    def test_metrics_recompute_from_held_out_predictions(self) -> None:
        indexed_metrics = self.metrics.set_index(["iteration", "model"])
        for key, frame in self.predictions.groupby(["iteration", "model"], sort=False):
            truth = frame["eta_ORR_true_V"].to_numpy(dtype=float)
            predicted = frame["eta_ORR_predicted_V"].to_numpy(dtype=float)
            expected = indexed_metrics.loc[key]
            # CSV artifacts retain 12 decimal places; allow only the resulting
            # sub-nanometric rounding difference when recomputing from them.
            self.assertAlmostEqual(float(root_mean_squared_error(truth, predicted)), float(expected["rmse"]), places=10)
            self.assertAlmostEqual(float(r2_score(truth, predicted)), float(expected["r2"]), places=10)
            self.assertAlmostEqual(float(mean_absolute_error(truth, predicted)), float(expected["mae"]), places=10)

    def test_summary_recomputes_from_all_outer_splits(self) -> None:
        indexed = self.summary.set_index("model")
        for model_name, frame in self.metrics.groupby("model"):
            row = indexed.loc[model_name]
            for metric in ("rmse", "r2", "mae"):
                self.assertAlmostEqual(float(frame[metric].mean()), float(row[f"{metric}_mean"]), places=11)
                self.assertAlmostEqual(float(frame[metric].std(ddof=1)), float(row[f"{metric}_std"]), places=11)
                self.assertAlmostEqual(float(frame[metric].median()), float(row[f"{metric}_median"]), places=11)
            crossfit = self.crossfit.loc[self.crossfit["model"] == model_name]
            truth = crossfit["eta_ORR_true_V"].to_numpy(dtype=float)
            predicted = crossfit["eta_ORR_crossfit_mean_predicted_V"].to_numpy(dtype=float)
            baseline = crossfit["outer_train_mean_crossfit_baseline_V"].to_numpy(dtype=float)
            self.assertAlmostEqual(float(root_mean_squared_error(truth, predicted)), float(row["crossfit_rmse"]), places=11)
            self.assertAlmostEqual(float(r2_score(truth, predicted)), float(row["crossfit_r2"]), places=11)
            self.assertAlmostEqual(float(mean_absolute_error(truth, predicted)), float(row["crossfit_mae"]), places=11)
            self.assertAlmostEqual(float(root_mean_squared_error(truth, baseline)), float(row["crossfit_baseline_rmse"]), places=11)
        # The redevelopment target is a material improvement over the original
        # five negative R2 values, not result-shopping to force every estimate
        # above zero when a model has no remaining descriptor signal.
        self.assertGreaterEqual(int((self.summary["crossfit_r2"] > 0).sum()), 4)
        self.assertGreater(float(self.summary["crossfit_r2"].min()), -0.01)
        self.assertTrue((self.summary["crossfit_rmse_skill_vs_train_mean"] > 0).all())
        expected_rank = self.summary["crossfit_rmse"].rank(method="min").astype(int)
        self.assertTrue((expected_rank == self.summary["rank_crossfit_rmse"]).all())

    def test_crossfit_predictions_recompute_from_repeated_outer_predictions(self) -> None:
        indexed = self.crossfit.set_index(["model", "row_index_zero_based"])
        for key, frame in self.predictions.groupby(["model", "row_index_zero_based"], sort=False):
            expected = indexed.loc[key]
            self.assertEqual(len(frame), 4)
            self.assertAlmostEqual(
                float(frame["eta_ORR_predicted_V"].mean()),
                float(expected["eta_ORR_crossfit_mean_predicted_V"]),
                places=11,
            )
            self.assertAlmostEqual(
                float(frame["outer_train_mean_baseline_V"].mean()),
                float(expected["outer_train_mean_crossfit_baseline_V"]),
                places=11,
            )

    def test_radar_normalization_is_honest_and_reproducible(self) -> None:
        score_columns = ["rmse_score", "r2_score", "mae_score"]
        self.assertTrue(((self.radar[score_columns] >= 0) & (self.radar[score_columns] <= 1)).all().all())
        self.assertTrue(np.allclose(self.radar[score_columns].min().to_numpy(), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(self.radar[score_columns].max().to_numpy(), 1.0, atol=1e-12))
        self.assertEqual(self.metadata["radar_normalization"], "within each cross-fitted metric across five models; direction aligned; best=1, worst=0; full axis 0-1")

    def test_static_figure_exports(self) -> None:
        png = OUTPUT / "model_metrics_radar.png"
        pdf = OUTPUT / "model_metrics_radar.pdf"
        svg = OUTPUT / "model_metrics_radar.svg"
        for path in (png, pdf, svg):
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 1000)
        with Image.open(png) as image:
            self.assertGreaterEqual(image.size[0], 6000)
            self.assertGreaterEqual(image.size[1], 3500)
            dpi = image.info.get("dpi")
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 600, delta=0.1)
            self.assertAlmostEqual(dpi[1], 600, delta=0.1)
        self.assertTrue(pdf.read_bytes().startswith(b"%PDF-"))
        ET.parse(svg)
        svg_text = svg.read_text(encoding="utf-8")
        selected_font = self.metadata["font"]["selected"]
        self.assertIn(selected_font, svg_text)

    def test_no_shap_or_full_data_model_artifact(self) -> None:
        self.assertFalse(self.metadata["shap_executed"])
        self.assertFalse(self.metadata["full_dataset_final_model_fitted"])
        deterministic_hashes = self.metadata["deterministic_result_sha256"]
        self.assertEqual(
            deterministic_hashes["outer_test_metrics_excluding_fit_seconds"],
            sha256_file(OUTPUT / "outer_test_metrics.csv")
            if "fit_seconds" not in self.metrics.columns
            else self._canonical_hash(self.metrics.drop(columns=["fit_seconds"])),
        )
        self.assertEqual(
            deterministic_hashes["crossfit_system_predictions"],
            self._canonical_hash(self.crossfit),
        )
        forbidden_model_files = {".pkl", ".pickle", ".joblib", ".onnx", ".pt", ".pth"}
        found_models = [path for path in OUTPUT.rglob("*") if path.suffix.lower() in forbidden_model_files]
        found_shap = [path for path in OUTPUT.rglob("*") if "shap" in path.name.lower()]
        self.assertEqual(found_models, [])
        self.assertEqual(found_shap, [])

    @staticmethod
    def _canonical_hash(frame: pd.DataFrame) -> str:
        payload = frame.to_csv(index=False, float_format="%.12f", lineterminator="\n").encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    unittest.main()
