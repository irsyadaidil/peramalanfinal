"""Modul pemuatan, pemetaan kolom, dan validasi dataset serta file acuan Excel."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

CANONICAL_COLUMNS = [
    "Tanggal",
    "Harga Bawang Putih",
    "Curah Hujan",
    "Jumlah Hari Hujan",
    "Inflasi",
]

COLUMN_ALIASES: dict[str, set[str]] = {
    "Tanggal": {
        "tanggal",
        "month",
        "date",
        "bulan",
        "periode",
        "tgl",
        "waktu",
    },
    "Harga Bawang Putih": {
        "harga bawang putih",
        "harga bawang putih (rp)",
        "garlic price (rp)",
        "garlic price",
        "garlic_price",
        "harga",
    },
    "Curah Hujan": {
        "curah hujan",
        "curah hujan (mm)",
        "rainfall (mm)",
        "rainfall",
    },
    "Jumlah Hari Hujan": {
        "jumlah hari hujan",
        "hari hujan",
        "number of rainy days",
        "rainy days",
    },
    "Inflasi": {
        "inflasi",
        "inflasi (%)",
        "inflation",
        "inflation (%)",
    },
}

DEFAULT_DATASET_PATH = Path("data/dataset_bawang_putih.xlsx")
ORIGINAL_BACKUP_PATH = Path("data/dataset_penelitian_asli.xlsx")
REFERENCE_EXCEL_PATHS = [
    Path("data/Hasil_Perhitungan_RF_Bawang_Putih_Revisi.xlsx"),
    Path("Hasil_Perhitungan_RF_Bawang_Putih_Revisi.xlsx"),
]


def _normalize_col_name(name: Any) -> str:
    """Menormalisasi nama kolom menjadi huruf kecil dengan spasi tunggal."""
    return re.sub(r"\s+", " ", str(name).strip().lower())


def _map_columns(columns: list[Any]) -> dict[str, str]:
    """Memetakan kolom mentah ke nama kolom kanonik penelitian."""
    mapping: dict[str, str] = {}
    used_canonical: set[str] = set()

    for raw_col in columns:
        norm = _normalize_col_name(raw_col)
        for canonical, aliases in COLUMN_ALIASES.items():
            if canonical in used_canonical:
                continue
            if norm in aliases:
                mapping[raw_col] = canonical
                used_canonical.add(canonical)
                break
    return mapping


def get_excel_sheet_names(file_bytes: bytes) -> list[str]:
    """Mengambil daftar nama sheet dari file Excel yang diunggah."""
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def _read_excel_auto_header(file_bytes: bytes, sheet_name: str | int = 0) -> pd.DataFrame:
    """Membaca sheet Excel dan mendeteksi baris header secara otomatis (maks. 10 baris awal)."""
    preview = pd.read_excel(
        io.BytesIO(file_bytes),
        sheet_name=sheet_name,
        header=None,
        nrows=10,
        engine="openpyxl",
    )

    header_row = 0
    best_match_count = -1
    for idx in range(len(preview)):
        row_values = [val for val in preview.iloc[idx].tolist() if pd.notna(val)]
        mapped = _map_columns(row_values)
        if len(mapped) > best_match_count:
            best_match_count = len(mapped)
            header_row = idx
        if len(mapped) == len(CANONICAL_COLUMNS):
            break

    return pd.read_excel(
        io.BytesIO(file_bytes),
        sheet_name=sheet_name,
        header=header_row,
        engine="openpyxl",
    )


def validate_and_standardize_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Memvalidasi dan menstandarkan DataFrame input ke format penelitian.

    Returns:
        Tuple berisi DataFrame standar (5 kolom kanonik) dan peta kolom asli ke kanonik.

    Raises:
        ValueError: Jika kolom wajib tidak ditemukan, format tanggal/angka salah, atau data tidak valid.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("File dataset kosong. Pastikan file berisi data penelitian yang lengkap.")

    # Hapus baris yang sepenuhnya kosong
    df = raw_df.dropna(how="all").copy()
    col_map = _map_columns(list(df.columns))
    missing = [col for col in CANONICAL_COLUMNS if col not in col_map.values()]

    if missing:
        found_cols = [str(c) for c in df.columns if not str(c).startswith("Unnamed:")]
        raise ValueError(
            "Format dataset tidak sesuai. Kolom wajib berikut tidak ditemukan: "
            f"{', '.join(missing)}.\n\n"
            "Dataset harus memiliki 5 variabel: Tanggal, Harga Bawang Putih, Curah Hujan, "
            "Jumlah Hari Hujan, dan Inflasi (mendukung nama kolom bahasa Indonesia maupun "
            "Inggris seperti Month, Garlic Price (Rp), Rainfall (mm), Number of Rainy Days, Inflation).\n"
            f"Kolom yang terbaca pada file: {', '.join(found_cols) if found_cols else '(tidak ada)'}."
        )

    reverse_map = {canonical: raw for raw, canonical in col_map.items()}
    standardized = pd.DataFrame()
    for canonical in CANONICAL_COLUMNS:
        standardized[canonical] = df[reverse_map[canonical]]

    # Hapus baris kosong pada semua kolom kanonik
    standardized = standardized.dropna(how="all").reset_index(drop=True)

    # Validasi Tanggal
    parsed_dates = pd.to_datetime(standardized["Tanggal"], errors="coerce")
    invalid_date_rows = standardized[parsed_dates.isna()].index.tolist()
    if invalid_date_rows:
        sample_rows = ", ".join(str(r + 1) for r in invalid_date_rows[:5])
        raise ValueError(
            f"Format tanggal tidak valid pada baris ke-{sample_rows}. "
            "Pastikan kolom Tanggal berisi tanggal atau bulan/tahun yang valid (misalnya 2016-01-01)."
        )
    standardized["Tanggal"] = parsed_dates

    # Validasi kolom numerik
    numeric_cols = ["Harga Bawang Putih", "Curah Hujan", "Jumlah Hari Hujan", "Inflasi"]
    for col in numeric_cols:
        numeric_series = pd.to_numeric(standardized[col], errors="coerce")
        invalid_num_rows = standardized[numeric_series.isna()].index.tolist()
        if invalid_num_rows:
            sample_rows = ", ".join(str(r + 1) for r in invalid_num_rows[:5])
            raise ValueError(
                f"Kolom '{col}' memiliki nilai kosong atau bukan angka pada baris ke-{sample_rows}."
            )
        standardized[col] = numeric_series.astype(float)

    if (standardized["Harga Bawang Putih"] <= 0).any():
        raise ValueError("Kolom 'Harga Bawang Putih' harus bernilai positif (> 0).")

    if standardized["Tanggal"].duplicated().any():
        dup_dates = standardized.loc[standardized["Tanggal"].duplicated(), "Tanggal"].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(
            f"Terdapat tanggal ganda dalam dataset: {', '.join(dup_dates[:5])}. "
            "Setiap bulan/tanggal harus bersifat unik."
        )

    if len(standardized) < 12:
        raise ValueError(
            f"Jumlah data terlalu sedikit ({len(standardized)} baris). "
            "Minimal diperlukan 12 baris data bulanan untuk proses lag, pembagian data, dan pemodelan."
        )

    standardized = standardized.sort_values("Tanggal").reset_index(drop=True)
    return standardized, {v: str(k) for k, v in col_map.items()}


def load_uploaded_dataset(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str], str]:
    """Membaca dan memvalidasi file Excel/CSV yang diunggah pengguna."""
    lower_name = filename.lower()
    used_sheet = "-"

    if lower_name.endswith(".csv"):
        try:
            raw_df = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            raw_df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin1")
        except Exception as exc:
            raise ValueError(f"Gagal membaca file CSV: {exc}") from exc
    elif lower_name.endswith((".xlsx", ".xls")):
        try:
            sheets = get_excel_sheet_names(file_bytes)
            if sheet_name and sheet_name in sheets:
                used_sheet = sheet_name
            elif "Dataset Asli" in sheets:
                used_sheet = "Dataset Asli"
            else:
                used_sheet = sheets[0]
            raw_df = _read_excel_auto_header(file_bytes, sheet_name=used_sheet)
        except Exception as exc:
            raise ValueError(f"Gagal membaca file Excel: {exc}") from exc
    else:
        raise ValueError("Format file tidak didukung. Unggah file Excel (.xlsx) atau CSV (.csv).")

    df_clean, col_map = validate_and_standardize_df(raw_df)
    return df_clean, col_map, used_sheet


def load_default_dataset() -> pd.DataFrame:
    """Memuat dataset default penelitian dari folder data/."""
    if not DEFAULT_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset default tidak ditemukan di '{DEFAULT_DATASET_PATH}'."
        )
    raw_df = pd.read_excel(DEFAULT_DATASET_PATH, engine="openpyxl")
    df_clean, _ = validate_and_standardize_df(raw_df)
    return df_clean


def save_dataset_to_excel(df: pd.DataFrame, path: Path = DEFAULT_DATASET_PATH) -> bool:
    """Menyimpan DataFrame dataset ke file Excel lokal agar perubahan CRUD persisten."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Dataset")
        return True
    except OSError:
        return False


def reset_to_original_research_dataset() -> pd.DataFrame:
    """Mengembalikan dataset dari salinan asli penelitian yang belum dimodifikasi."""
    source_path = ORIGINAL_BACKUP_PATH if ORIGINAL_BACKUP_PATH.exists() else DEFAULT_DATASET_PATH
    raw_df = pd.read_excel(source_path, engine="openpyxl")
    df_clean, _ = validate_and_standardize_df(raw_df)
    save_dataset_to_excel(df_clean, DEFAULT_DATASET_PATH)
    return df_clean


def _ensure_unique_year_month(df: pd.DataFrame, new_date: pd.Timestamp, exclude_date: pd.Timestamp | None = None) -> None:
    """Memastikan tidak ada dua baris data untuk bulan dan tahun kalender yang sama."""
    check_df = df if exclude_date is None else df[df["Tanggal"] != exclude_date]
    new_ym = new_date.to_period("M")
    existing_ym = check_df["Tanggal"].dt.to_period("M")
    if (existing_ym == new_ym).any():
        raise ValueError(
            f"Data untuk periode {new_date.strftime('%Y-%m')} sudah ada. "
            "Gunakan menu Edit Data jika ingin memperbarui periode tersebut."
        )


def create_data_row(
    df: pd.DataFrame,
    tanggal: Any,
    harga: float,
    curah_hujan: float,
    hari_hujan: int,
    inflasi: float,
) -> pd.DataFrame:
    """Menambahkan satu baris data baru (Create), memvalidasi, dan mengurutkan berdasarkan tanggal."""
    parsed_date = pd.to_datetime(tanggal)
    _ensure_unique_year_month(df, parsed_date)
    new_row = pd.DataFrame(
        [
            {
                "Tanggal": parsed_date,
                "Harga Bawang Putih": float(harga),
                "Curah Hujan": float(curah_hujan),
                "Jumlah Hari Hujan": float(hari_hujan),
                "Inflasi": float(inflasi),
            }
        ]
    )
    combined = pd.concat([df, new_row], ignore_index=True)
    validated, _ = validate_and_standardize_df(combined)
    return validated


def update_data_row(
    df: pd.DataFrame,
    target_date: pd.Timestamp,
    tanggal_baru: Any,
    harga: float,
    curah_hujan: float,
    hari_hujan: int,
    inflasi: float,
) -> pd.DataFrame:
    """Memperbarui satu baris data berdasarkan tanggal asal (Update) dan memvalidasi ulang."""
    parsed_new_date = pd.to_datetime(tanggal_baru)
    mask = df["Tanggal"] == pd.to_datetime(target_date)
    if not mask.any():
        raise ValueError("Data yang dipilih untuk diubah tidak ditemukan.")

    _ensure_unique_year_month(df, parsed_new_date, exclude_date=pd.to_datetime(target_date))
    updated = df.copy()
    updated.loc[mask, "Tanggal"] = parsed_new_date
    updated.loc[mask, "Harga Bawang Putih"] = float(harga)
    updated.loc[mask, "Curah Hujan"] = float(curah_hujan)
    updated.loc[mask, "Jumlah Hari Hujan"] = float(hari_hujan)
    updated.loc[mask, "Inflasi"] = float(inflasi)
    validated, _ = validate_and_standardize_df(updated)
    return validated


def delete_data_rows(df: pd.DataFrame, target_dates: list[pd.Timestamp]) -> pd.DataFrame:
    """Menghapus satu atau beberapa baris data (Delete) dengan batas minimum 12 baris."""
    if not target_dates:
        raise ValueError("Pilih minimal satu baris data yang ingin dihapus.")

    dates_to_drop = {pd.to_datetime(d) for d in target_dates}
    remaining = df[~df["Tanggal"].isin(dates_to_drop)].copy().reset_index(drop=True)
    if len(remaining) < 12:
        raise ValueError(
            f"Penghapusan dibatalkan. Sisa data ({len(remaining)} baris) kurang dari batas minimum 12 baris."
        )
    validated, _ = validate_and_standardize_df(remaining)
    return validated


def create_template_excel_bytes(df: pd.DataFrame) -> bytes:
    """Menghasilkan file Excel (.xlsx) di memori untuk template atau ekspor data."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Dataset")
    return output.getvalue()


def load_reference_excel_validation() -> dict[str, Any] | None:
    """Membaca metrik evaluasi, feature importance, dan prediksi 2024 dari file acuan Excel."""
    ref_path = next((p for p in REFERENCE_EXCEL_PATHS if p.exists()), None)
    if ref_path is None:
        return None

    wb = openpyxl.load_workbook(ref_path, data_only=True)
    try:
        # 1. Evaluasi Model
        eval_ws = wb["Evaluasi Model"]
        eval_rows = {}
        for row_idx in [4, 5]:
            model_name = eval_ws.cell(row_idx, 1).value
            if model_name:
                eval_rows[str(model_name)] = {
                    "MAE": float(eval_ws.cell(row_idx, 2).value),
                    "RMSE": float(eval_ws.cell(row_idx, 3).value),
                    "MAPE": float(eval_ws.cell(row_idx, 4).value),
                    "R2": float(eval_ws.cell(row_idx, 5).value),
                }

        # 2. Feature Importance
        fi_ws = wb["Feature Importance"]
        fi_rows = []
        for row_idx in range(4, 9):
            var_name = fi_ws.cell(row_idx, 1).value
            if var_name:
                fi_rows.append(
                    {
                        "Variabel": str(var_name),
                        "Keterangan": str(fi_ws.cell(row_idx, 2).value),
                        "Importance": float(fi_ws.cell(row_idx, 3).value),
                        "Persentase (%)": float(fi_ws.cell(row_idx, 4).value),
                    }
                )

        # 3. Prediksi 2024
        p24_ws = wb["Prediksi 2024"]
        p24_rows = []
        for row_idx in range(4, 16):
            bulan_val = p24_ws.cell(row_idx, 1).value
            if bulan_val is not None:
                p24_rows.append(
                    {
                        "Tanggal": pd.to_datetime(bulan_val),
                        "Prediksi Harga 2024 (Excel)": float(p24_ws.cell(row_idx, 7).value),
                    }
                )

        return {
            "path": str(ref_path),
            "evaluasi": eval_rows,
            "feature_importance": pd.DataFrame(fi_rows),
            "prediksi_2024": pd.DataFrame(p24_rows),
        }
    finally:
        wb.close()
