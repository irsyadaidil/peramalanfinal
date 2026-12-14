"""Modul preprocessing data deret waktu dan pembagian data kronologis."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

BULAN_INDONESIA = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

FEATURE_COLS = ["X1", "X2", "X3", "X4", "X5"]

FEATURE_DESCRIPTIONS = {
    "X1": "Harga bawang putih bulan sebelumnya (lag-1)",
    "X2": "Curah hujan bulan berjalan (mm)",
    "X3": "Jumlah hari hujan bulan berjalan",
    "X4": "Inflasi bulan berjalan (%)",
    "X5": "Nomor bulan (1–12)",
}


@dataclass
class SplitResult:
    """Hasil pembagian data training dan testing secara kronologis."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    is_research_split: bool
    note: str


def format_bulan_tahun(dt: pd.Timestamp) -> str:
    """Memformat tanggal menjadi 'Bulan Tahun' dalam bahasa Indonesia."""
    return f"{BULAN_INDONESIA[int(dt.month)]} {int(dt.year)}"


def preprocess_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Melakukan preprocessing data sesuai metodologi penelitian.

    Tahapan:
    1. Mengurutkan data berdasarkan tanggal secara menaik.
    2. Membentuk fitur X1 (harga t-1), X2 (curah hujan), X3 (hari hujan),
       X4 (inflasi), X5 (nomor bulan), target Y (harga t), dan Baseline Naive (X1).
    3. Menghapus baris yang tidak memiliki nilai lengkap akibat proses lag.

    Returns:
        Tuple (df_sorted, df_preprocessed, df_dropped).
    """
    df = raw_df.copy()
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    df = df.sort_values("Tanggal").reset_index(drop=True)

    work = pd.DataFrame(
        {
            "Tanggal": df["Tanggal"],
            "Bulan Target": df["Tanggal"].apply(format_bulan_tahun),
            "X1": df["Harga Bawang Putih"].shift(1),
            "X2": df["Curah Hujan"].astype(float),
            "X3": df["Jumlah Hari Hujan"].astype(float),
            "X4": df["Inflasi"].astype(float),
            "X5": df["Tanggal"].dt.month.astype(int),
            "Y": df["Harga Bawang Putih"].astype(float),
        }
    )
    work["Baseline Naive"] = work["X1"]

    missing_mask = work[FEATURE_COLS + ["Y"]].isna().any(axis=1)
    df_dropped = work[missing_mask].copy().reset_index(drop=True)
    df_preprocessed = work[~missing_mask].copy().reset_index(drop=True)

    return df, df_preprocessed, df_dropped


def split_data_chronological(df_preprocessed: pd.DataFrame) -> SplitResult:
    """Membagi data secara kronologis: 71 training (Feb 2016–Des 2021) dan 24 testing (Jan 2022–Des 2023).

    Jika dataset pengguna memiliki rentang waktu berbeda, dilakukan pembagian kronologis
    otomatis (75% data awal untuk training, 25% data akhir untuk testing) dengan catatan jelas.
    """
    train_mask = df_preprocessed["Tanggal"] <= pd.Timestamp("2021-12-31")
    test_mask = (df_preprocessed["Tanggal"] >= pd.Timestamp("2022-01-01")) & (
        df_preprocessed["Tanggal"] <= pd.Timestamp("2023-12-31")
    )

    train_research = df_preprocessed[train_mask].copy().reset_index(drop=True)
    test_research = df_preprocessed[test_mask].copy().reset_index(drop=True)

    if len(train_research) == 71 and len(test_research) == 24:
        return SplitResult(
            train_df=train_research,
            test_df=test_research,
            is_research_split=True,
            note=(
                "Pembagian kronologis sesuai penelitian: 71 data training "
                "(Februari 2016–Desember 2021) dan 24 data testing (Januari 2022–Desember 2023)."
            ),
        )

    if len(train_research) >= 12 and len(test_research) >= 6:
        return SplitResult(
            train_df=train_research,
            test_df=test_research,
            is_research_split=False,
            note=(
                f"Pembagian kronologis berdasarkan batas tahun penelitian (<= Des 2021 dan 2022–2023): "
                f"{len(train_research)} data training dan {len(test_research)} data testing."
            ),
        )

    n_total = len(df_preprocessed)
    n_test = max(1, min(24, round(n_total * 0.25)))
    n_train = n_total - n_test
    train_fallback = df_preprocessed.iloc[:n_train].copy().reset_index(drop=True)
    test_fallback = df_preprocessed.iloc[n_train:].copy().reset_index(drop=True)

    return SplitResult(
        train_df=train_fallback,
        test_df=test_fallback,
        is_research_split=False,
        note=(
            f"Rentang periode dataset berbeda dari periode penelitian (2016–2023). "
            f"Pembagian dilakukan secara kronologis 75%/25%: {len(train_fallback)} data training "
            f"dan {len(test_fallback)} data testing."
        ),
    )
