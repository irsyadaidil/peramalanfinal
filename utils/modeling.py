"""Modul pemodelan Random Forest Regression, evaluasi, ekstraksi pohon, dan prediksi 2024."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from utils.preprocessing import BULAN_INDONESIA, FEATURE_COLS, format_bulan_tahun

MODEL_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 5,
    "max_features": 1.0,
    "bootstrap": True,
    "random_state": 42,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
}

FEATURE_LABELS: dict[str, str] = {
    "X1": "Harga bulan sebelumnya",
    "X2": "Curah hujan",
    "X3": "Jumlah hari hujan",
    "X4": "Inflasi",
    "X5": "Nomor bulan",
}


@dataclass
class ModelingArtifacts:
    """Wadah seluruh hasil pelatihan, evaluasi, feature importance, dan prediksi 2024."""

    model_eval: RandomForestRegressor
    model_full: RandomForestRegressor
    comparison_df: pd.DataFrame
    tree_predictions_df: pd.DataFrame
    metrics_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    forecast_2024_df: pd.DataFrame
    forecast_year: int
    last_actual_date: pd.Timestamp
    last_actual_price: float
    historical_years_label: str


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Menghitung metrik evaluasi MAE, RMSE, MAPE (%), dan R²."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "R2": float(r2_score(y_true, y_pred)),
    }


def extract_tree_structure(estimator: Any) -> pd.DataFrame:
    """Mengekstrak tabel struktur node dari satu pohon keputusan CART."""
    tree = estimator.tree_
    rows = []

    def _traverse(node_id: int, depth: int) -> None:
        left_child = int(tree.children_left[node_id])
        right_child = int(tree.children_right[node_id])
        is_leaf = left_child == right_child

        if is_leaf:
            feature_name = "Daun (Leaf)"
            threshold_val = None
            node_type = "Daun"
        else:
            feat_idx = int(tree.feature[node_id])
            feat_code = FEATURE_COLS[feat_idx]
            feature_name = f"{feat_code} ({FEATURE_LABELS[feat_code]})"
            threshold_val = float(tree.threshold[node_id])
            node_type = "Split"

        rows.append(
            {
                "Node ID": node_id,
                "Kedalaman": depth,
                "Tipe Node": node_type,
                "Fitur Pemisah": feature_name,
                "Nilai Batas (Threshold)": threshold_val,
                "Left Child": None if is_leaf else left_child,
                "Right Child": None if is_leaf else right_child,
                "Jumlah Sampel Node": int(tree.n_node_samples[node_id]),
                "Nilai Prediksi Node (Rp)": float(tree.value[node_id][0][0]),
            }
        )
        if not is_leaf:
            _traverse(left_child, depth + 1)
            _traverse(right_child, depth + 1)

    _traverse(0, 0)
    return pd.DataFrame(rows).sort_values("Node ID").reset_index(drop=True)


def extract_tree_test_paths(estimator: Any, test_df: pd.DataFrame) -> pd.DataFrame:
    """Menelusuri jalur keputusan dan prediksi satu pohon untuk setiap baris data uji."""
    tree = estimator.tree_
    x_test = test_df[FEATURE_COLS].to_numpy()
    leaf_ids = estimator.apply(x_test)
    tree_preds = estimator.predict(x_test)
    indicator = estimator.decision_path(x_test)

    records = []
    for idx in range(len(test_df)):
        node_indices = indicator.indices[indicator.indptr[idx] : indicator.indptr[idx + 1]]
        path_parts = []
        for pos, node_id in enumerate(node_indices):
            if pos == len(node_indices) - 1:
                path_parts.append(f"Daun {node_id}")
            else:
                feat_idx = int(tree.feature[node_id])
                feat_code = FEATURE_COLS[feat_idx]
                thresh = float(tree.threshold[node_id])
                next_node = int(node_indices[pos + 1])
                if next_node == int(tree.children_left[node_id]):
                    path_parts.append(f"Node {node_id}: {feat_code} <= {thresh:,.2f} (kiri)")
                else:
                    path_parts.append(f"Node {node_id}: {feat_code} > {thresh:,.2f} (kanan)")

        records.append(
            {
                "Bulan Uji": test_df.loc[idx, "Bulan Target"],
                "Harga Aktual (Rp)": float(test_df.loc[idx, "Y"]),
                "Prediksi Pohon (Rp)": float(tree_preds[idx]),
                "Nomor Daun": int(leaf_ids[idx]),
                "Jalur Keputusan": " -> ".join(path_parts),
            }
        )
    return pd.DataFrame(records)


def _forecast_next_year(
    raw_sorted_df: pd.DataFrame,
    df_preprocessed: pd.DataFrame,
) -> tuple[pd.DataFrame, int, pd.Timestamp, float, str, RandomForestRegressor]:
    """Melatih ulang model pada seluruh data berlabel dan memprediksi 12 bulan ke depan."""
    rf_full = RandomForestRegressor(**MODEL_PARAMS)
    rf_full.fit(df_preprocessed[FEATURE_COLS], df_preprocessed["Y"])

    # Gunakan data historis 2016-2023 jika tersedia, atau seluruh tahun historis dataset
    hist_df = raw_sorted_df[raw_sorted_df["Tanggal"] <= pd.Timestamp("2023-12-31")].copy()
    if hist_df.empty or len(hist_df) < 12:
        hist_df = raw_sorted_df.copy()

    min_year = int(hist_df["Tanggal"].dt.year.min())
    max_year = int(hist_df["Tanggal"].dt.year.max())
    historical_years_label = f"{min_year}–{max_year}"

    # Rata-rata historis per bulan kalender (1-12) untuk X2, X3, X4
    monthly_means = (
        hist_df.assign(Bulan=hist_df["Tanggal"].dt.month)
        .groupby("Bulan")[["Curah Hujan", "Jumlah Hari Hujan", "Inflasi"]]
        .mean()
    )
    overall_means = hist_df[["Curah Hujan", "Jumlah Hari Hujan", "Inflasi"]].mean()

    last_row = raw_sorted_df.iloc[-1]
    last_actual_date = pd.Timestamp(last_row["Tanggal"])
    last_actual_price = float(last_row["Harga Bawang Putih"])
    forecast_year = 2024 if last_actual_date.year == 2023 else int(last_actual_date.year) + 1

    prev_price = last_actual_price
    rows = []
    for month_num in range(1, 13):
        if month_num in monthly_means.index:
            x2 = float(monthly_means.loc[month_num, "Curah Hujan"])
            x3 = float(monthly_means.loc[month_num, "Jumlah Hari Hujan"])
            x4 = float(monthly_means.loc[month_num, "Inflasi"])
        else:
            x2 = float(overall_means["Curah Hujan"])
            x3 = float(overall_means["Jumlah Hari Hujan"])
            x4 = float(overall_means["Inflasi"])

        x_input = pd.DataFrame(
            [{"X1": prev_price, "X2": x2, "X3": x3, "X4": x4, "X5": month_num}]
        )
        pred_price = float(rf_full.predict(x_input)[0])
        target_date = pd.Timestamp(year=forecast_year, month=month_num, day=1)

        rows.append(
            {
                "Tanggal": target_date,
                "Bulan": f"{BULAN_INDONESIA[month_num]} {forecast_year}",
                "X1 Harga Bulan Sebelumnya (Rp)": prev_price,
                "X2 Curah Hujan Asumsi (mm)": x2,
                "X3 Hari Hujan Asumsi": x3,
                "X4 Inflasi Asumsi (%)": x4,
                "X5 Nomor Bulan": month_num,
                "Prediksi Harga (Rp)": pred_price,
                "Sumber X1": (
                    f"Aktual {format_bulan_tahun(last_actual_date)}"
                    if month_num == 1
                    else f"Prediksi {BULAN_INDONESIA[month_num - 1]} {forecast_year}"
                ),
            }
        )
        prev_price = pred_price

    return (
        pd.DataFrame(rows),
        forecast_year,
        last_actual_date,
        last_actual_price,
        historical_years_label,
        rf_full,
    )


def run_random_forest_pipeline(
    raw_sorted_df: pd.DataFrame,
    df_preprocessed: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> ModelingArtifacts:
    """Menjalankan pelatihan RF, evaluasi vs Baseline Naive, feature importance, dan proyeksi 2024."""
    rf_eval = RandomForestRegressor(**MODEL_PARAMS)
    rf_eval.fit(train_df[FEATURE_COLS], train_df["Y"])

    x_test = test_df[FEATURE_COLS]
    y_test = test_df["Y"].to_numpy(dtype=float)
    pred_rf = rf_eval.predict(x_test)
    pred_naive = test_df["Baseline Naive"].to_numpy(dtype=float)

    # Prediksi seluruh 100 pohon secara individual untuk transparansi ensemble averaging
    x_test_np = x_test.to_numpy()
    per_tree_preds = np.column_stack([est.predict(x_test_np) for est in rf_eval.estimators_])
    tree_cols = {f"Pohon {i + 1}": per_tree_preds[:, i] for i in range(len(rf_eval.estimators_))}
    tree_predictions_df = pd.DataFrame({"Bulan Uji": test_df["Bulan Target"], **tree_cols})
    tree_predictions_df["Rata-rata 100 Pohon (RF)"] = per_tree_preds.mean(axis=1)

    comparison_df = pd.DataFrame(
        {
            "Tanggal": test_df["Tanggal"],
            "Bulan": test_df["Bulan Target"],
            "Harga Aktual (Rp)": y_test,
            "Prediksi Random Forest (Rp)": pred_rf,
            "Prediksi Baseline Naive (Rp)": pred_naive,
            "Error Absolut RF (Rp)": np.abs(y_test - pred_rf),
            "Error Absolut Naive (Rp)": np.abs(y_test - pred_naive),
            "APE RF (%)": np.abs(y_test - pred_rf) / y_test * 100.0,
            "APE Naive (%)": np.abs(y_test - pred_naive) / y_test * 100.0,
        }
    )

    rf_metrics = compute_regression_metrics(y_test, pred_rf)
    naive_metrics = compute_regression_metrics(y_test, pred_naive)
    metrics_df = pd.DataFrame(
        [
            {"Model": "Random Forest", **rf_metrics},
            {"Model": "Baseline Naive", **naive_metrics},
        ]
    )

    importances = rf_eval.feature_importances_
    feature_importance_df = pd.DataFrame(
        {
            "Variabel": FEATURE_COLS,
            "Keterangan": [FEATURE_LABELS[col] for col in FEATURE_COLS],
            "Importance": importances,
            "Persentase (%)": importances * 100.0,
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    (
        forecast_2024_df,
        forecast_year,
        last_actual_date,
        last_actual_price,
        historical_years_label,
        rf_full,
    ) = _forecast_next_year(raw_sorted_df, df_preprocessed)

    return ModelingArtifacts(
        model_eval=rf_eval,
        model_full=rf_full,
        comparison_df=comparison_df,
        tree_predictions_df=tree_predictions_df,
        metrics_df=metrics_df,
        feature_importance_df=feature_importance_df,
        forecast_2024_df=forecast_2024_df,
        forecast_year=forecast_year,
        last_actual_date=last_actual_date,
        last_actual_price=last_actual_price,
        historical_years_label=historical_years_label,
    )
