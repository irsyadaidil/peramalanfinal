"""Modul visualisasi grafik dengan Matplotlib, Seaborn, dan plot_tree Scikit-learn."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns
from sklearn.tree import plot_tree

# Palet warna konsisten untuk seluruh aplikasi
PALETTE = {
    "primary": "#1B4332",
    "secondary": "#2D6A4F",
    "accent": "#D97706",
    "naive": "#475569",
    "danger": "#DC2626",
    "bg_soft": "#F8FAFC",
    "grid": "#E2E8F0",
    "text": "#0F172A",
}

sns.set_theme(style="whitegrid", font_scale=0.95)


def _format_rp(val: float, _pos: int | None = None) -> str:
    """Memformat angka ke format Rupiah ringkas (titik pemisah ribuan)."""
    return f"Rp {val:,.0f}".replace(",", ".")


def _style_ax(ax: plt.Axes) -> None:
    """Menerapkan gaya visual konsisten pada sumbu grafik."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.45, color=PALETTE["grid"])
    ax.tick_params(colors=PALETTE["text"])


def plot_price_history(
    raw_sorted_df: pd.DataFrame,
    split_date: pd.Timestamp | None = None,
) -> plt.Figure:
    """Membuat grafik perkembangan harga bawang putih historis."""
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=130)
    ax.plot(
        raw_sorted_df["Tanggal"],
        raw_sorted_df["Harga Bawang Putih"],
        color=PALETTE["secondary"],
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label="Harga Bawang Putih Aktual",
    )

    if split_date is not None:
        ax.axvline(
            split_date,
            color=PALETTE["accent"],
            linestyle="--",
            linewidth=1.6,
            label="Batas Awal Data Testing",
        )

    ax.set_title(
        "Perkembangan Harga Bawang Putih Bulanan",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["text"],
        pad=12,
    )
    ax.set_xlabel("Periode", fontsize=10)
    ax.set_ylabel("Harga (Rp)", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_rp))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"])
    _style_ax(ax)
    fig.tight_layout()
    return fig


def plot_split_timeline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> plt.Figure:
    """Memvisualisasikan pembagian data training dan testing secara kronologis."""
    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=130)
    ax.plot(
        train_df["Tanggal"],
        train_df["Y"],
        color=PALETTE["secondary"],
        linewidth=2.2,
        label=f"Data Training ({len(train_df)} data)",
    )
    ax.plot(
        test_df["Tanggal"],
        test_df["Y"],
        color=PALETTE["accent"],
        linewidth=2.2,
        label=f"Data Testing ({len(test_df)} data)",
    )
    ax.axvline(
        test_df["Tanggal"].iloc[0],
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.4,
        alpha=0.8,
        label="Titik Pemisahan Kronologis",
    )

    ax.set_title(
        "Pembagian Data Training dan Testing Secara Kronologis",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["text"],
        pad=12,
    )
    ax.set_xlabel("Periode", fontsize=10)
    ax.set_ylabel("Harga Bawang Putih (Rp)", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_rp))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"])
    _style_ax(ax)
    fig.tight_layout()
    return fig


def plot_decision_tree(estimator: object, tree_number: int) -> plt.Figure:
    """Memvisualisasikan struktur satu pohon keputusan CART dari Random Forest."""
    fig, ax = plt.subplots(figsize=(26, 11), dpi=140)
    feature_names = [
        "X1 (Harga t-1)",
        "X2 (Curah Hujan)",
        "X3 (Hari Hujan)",
        "X4 (Inflasi)",
        "X5 (Bulan)",
    ]
    plot_tree(
        estimator,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        precision=2,
        impurity=False,
        proportion=False,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        f"Struktur Pohon Keputusan ke-{tree_number} (max_depth=5)",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["text"],
        pad=14,
    )
    fig.tight_layout()
    return fig


def plot_actual_vs_predictions(comparison_df: pd.DataFrame) -> plt.Figure:
    """Membuat grafik perbandingan harga aktual, prediksi Random Forest, dan Baseline Naive."""
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=130)
    ax.plot(
        comparison_df["Tanggal"],
        comparison_df["Harga Aktual (Rp)"],
        color=PALETTE["text"],
        linewidth=2.4,
        marker="o",
        markersize=4.5,
        label="Harga Aktual",
    )
    ax.plot(
        comparison_df["Tanggal"],
        comparison_df["Prediksi Random Forest (Rp)"],
        color=PALETTE["secondary"],
        linewidth=2.2,
        marker="s",
        markersize=4.2,
        label="Prediksi Random Forest",
    )
    ax.plot(
        comparison_df["Tanggal"],
        comparison_df["Prediksi Baseline Naive (Rp)"],
        color=PALETTE["accent"],
        linewidth=1.9,
        linestyle="--",
        marker="^",
        markersize=4.0,
        label="Prediksi Baseline Naive",
    )

    ax.set_title(
        "Perbandingan Harga Aktual vs Prediksi Random Forest dan Baseline Naive (Data Testing)",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["text"],
        pad=12,
    )
    ax.set_xlabel("Periode Uji", fontsize=10)
    ax.set_ylabel("Harga (Rp)", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_rp))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"])
    _style_ax(ax)
    fig.tight_layout()
    return fig


def plot_feature_importance(feature_importance_df: pd.DataFrame) -> plt.Figure:
    """Membuat grafik batang horizontal persentase kontribusi masing-masing variabel."""
    plot_df = feature_importance_df.sort_values("Persentase (%)", ascending=True).copy()
    plot_df["Label"] = plot_df["Variabel"] + " — " + plot_df["Keterangan"]

    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
    colors = [
        PALETTE["secondary"] if val == plot_df["Persentase (%)"].max() else "#52B788"
        for val in plot_df["Persentase (%)"]
    ]
    bars = ax.barh(plot_df["Label"], plot_df["Persentase (%)"], color=colors, height=0.58)

    max_val = float(plot_df["Persentase (%)"].max())
    for bar, pct in zip(bars, plot_df["Persentase (%)"]):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.2f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["text"],
        )

    ax.set_xlim(0, max_val * 1.18)
    ax.set_title(
        "Tingkat Kepentingan Fitur (Feature Importance) Random Forest",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["text"],
        pad=12,
    )
    ax.set_xlabel("Kontribusi Kepentingan (%)", fontsize=10)
    ax.set_ylabel("")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def plot_forecast_2024(
    raw_sorted_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    forecast_year: int,
) -> plt.Figure:
    """Membuat grafik proyeksi harga 12 bulan ke depan beserta konteks historis terakhir."""
    recent_hist = raw_sorted_df.tail(24).copy()

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=130)
    ax.plot(
        recent_hist["Tanggal"],
        recent_hist["Harga Bawang Putih"],
        color=PALETTE["secondary"],
        linewidth=2.2,
        marker="o",
        markersize=4,
        label="Harga Aktual (24 Bulan Terakhir)",
    )

    # Hubungkan titik aktual terakhir dengan titik prediksi pertama agar garis bersambung
    bridge_dates = pd.concat(
        [recent_hist["Tanggal"].iloc[[-1]], forecast_df["Tanggal"]],
        ignore_index=True,
    )
    bridge_vals = pd.concat(
        [recent_hist["Harga Bawang Putih"].iloc[[-1]], forecast_df["Prediksi Harga (Rp)"]],
        ignore_index=True,
    )
    ax.plot(
        bridge_dates,
        bridge_vals,
        color=PALETTE["accent"],
        linewidth=2.3,
        linestyle="--",
        marker="s",
        markersize=4.8,
        label=f"Proyeksi Random Forest Tahun {forecast_year}",
    )

    for _, row in forecast_df.iterrows():
        ax.annotate(
            f"{row['Prediksi Harga (Rp)']:,.0f}".replace(",", "."),
            (row["Tanggal"], row["Prediksi Harga (Rp)"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7.5,
            color=PALETTE["text"],
        )

    ax.set_title(
        f"Proyeksi Harga Bawang Putih Tahun {forecast_year} (Metode Rekursif + Asumsi Historis)",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["text"],
        pad=12,
    )
    ax.set_xlabel("Periode", fontsize=10)
    ax.set_ylabel("Harga (Rp)", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_rp))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"])
    _style_ax(ax)
    fig.tight_layout()
    return fig
