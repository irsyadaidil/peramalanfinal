"""Aplikasi Web Prediksi Harga Bawang Putih Menggunakan Random Forest Regression."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import (
    create_template_excel_bytes,
    get_excel_sheet_names,
    load_default_dataset,
    load_reference_excel_validation,
    load_uploaded_dataset,
)
from utils.modeling import (
    MODEL_PARAMS,
    ModelingArtifacts,
    extract_tree_structure,
    extract_tree_test_paths,
    run_random_forest_pipeline,
)
from utils.preprocessing import (
    FEATURE_DESCRIPTIONS,
    SplitResult,
    format_bulan_tahun,
    preprocess_dataset,
    split_data_chronological,
)
from utils.visualization import (
    plot_actual_vs_predictions,
    plot_decision_tree,
    plot_feature_importance,
    plot_forecast_2024,
    plot_price_history,
    plot_split_timeline,
)

st.set_page_config(
    page_title="Prediksi Harga Bawang Putih - Random Forest",
    page_icon="🧄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .hero-card h1 {
        color: #FFFFFF;
        font-size: 1.7rem;
        margin-bottom: 0.4rem;
    }
    .hero-card p {
        color: #E2F1E8;
        margin: 0;
        font-size: 0.98rem;
        line-height: 1.5;
    }
    .info-box {
        background-color: #F1F8F4;
        border-left: 4px solid #2D6A4F;
        padding: 0.9rem 1.1rem;
        border-radius: 6px;
        margin: 0.8rem 0 1rem 0;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 0.8rem 1rem;
        border-radius: 10px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MENU_ITEMS = [
    "Dashboard",
    "Upload Dataset",
    "Preprocessing",
    "Pembagian Data",
    "Pemodelan Random Forest",
    "Visualisasi Pohon",
    "Evaluasi Model",
    "Feature Importance",
    "Prediksi Tahun 2024",
]


def _fmt_rp(value: float) -> str:
    """Memformat angka menjadi string Rupiah Indonesia."""
    return f"Rp {value:,.0f}".replace(",", ".")


def _fmt_rp_decimal(value: float) -> str:
    """Memformat angka menjadi string Rupiah dengan 2 desimal."""
    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"Rp {formatted}"


def _init_session_state() -> None:
    """Menginisialisasi dataset default pada session_state saat aplikasi pertama kali dibuka."""
    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = load_default_dataset()
        st.session_state["dataset_source"] = "Dataset Penelitian Default (data/dataset_bawang_putih.xlsx)"
        st.session_state["is_default_dataset"] = True
        st.session_state["column_mapping"] = {
            col: col for col in st.session_state["raw_df"].columns
        }


@st.cache_data(show_spinner=False)
def _run_pipeline_cached(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitResult, ModelingArtifacts]:
    """Menjalankan preprocessing, pembagian data, dan pemodelan secara ter-cache."""
    raw_sorted, df_prep, df_dropped = preprocess_dataset(raw_df)
    split_res = split_data_chronological(df_prep)
    artifacts = run_random_forest_pipeline(
        raw_sorted_df=raw_sorted,
        df_preprocessed=df_prep,
        train_df=split_res.train_df,
        test_df=split_res.test_df,
    )
    return raw_sorted, df_prep, df_dropped, split_res, artifacts


def _render_sidebar(raw_sorted: pd.DataFrame, df_prep: pd.DataFrame) -> str:
    """Merender navigasi sidebar dan ringkasan dataset aktif."""
    with st.sidebar:
        st.markdown("## 🧄 Menu Navigasi")
        selected_menu = st.radio(
            "Pilih halaman:",
            MENU_ITEMS,
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("### Informasi Dataset Aktif")
        st.caption(f"**Sumber:** {st.session_state['dataset_source']}")
        start_period = format_bulan_tahun(raw_sorted["Tanggal"].iloc[0])
        end_period = format_bulan_tahun(raw_sorted["Tanggal"].iloc[-1])
        st.caption(f"**Periode:** {start_period} – {end_period}")
        st.caption(f"**Jumlah data mentah:** {len(raw_sorted)} bulan")
        st.caption(f"**Data siap model (setelah lag):** {len(df_prep)} bulan")
        st.divider()
        st.caption("Model: Random Forest Regression (100 pohon, max_depth=5, random_state=42)")
    return selected_menu


def _render_dashboard(
    raw_sorted: pd.DataFrame,
    df_prep: pd.DataFrame,
    split_res: SplitResult,
    artifacts: ModelingArtifacts,
) -> None:
    """Halaman 1: Dashboard utama."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>Sistem Prediksi Harga Bawang Putih Menggunakan Algoritma Random Forest Regression</h1>
            <p>
                Aplikasi web berbasis penelitian untuk memprediksi harga bawang putih bulanan menggunakan
                fitur lag-1 harga, curah hujan, jumlah hari hujan, inflasi, dan nomor bulan,
                lengkap dengan evaluasi terhadap Baseline Naive, visualisasi pohon keputusan, serta
                proyeksi harga tahun 2024.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    start_period = format_bulan_tahun(raw_sorted["Tanggal"].iloc[0])
    end_period = format_bulan_tahun(raw_sorted["Tanggal"].iloc[-1])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Data Mentah", f"{len(raw_sorted)} bulan")
    col2.metric("Data Siap Model", f"{len(df_prep)} baris", f"Train {len(split_res.train_df)} | Test {len(split_res.test_df)}")
    col3.metric("Rentang Periode", f"{raw_sorted['Tanggal'].dt.year.min()}–{raw_sorted['Tanggal'].dt.year.max()}", f"{start_period} – {end_period}")
    col4.metric(
        "Harga Terakhir Aktual",
        _fmt_rp(artifacts.last_actual_price),
        format_bulan_tahun(artifacts.last_actual_date),
    )

    st.subheader("Ringkasan Hasil Evaluasi Model (Data Testing)")
    rf_row = artifacts.metrics_df.loc[artifacts.metrics_df["Model"] == "Random Forest"].iloc[0]
    naive_row = artifacts.metrics_df.loc[artifacts.metrics_df["Model"] == "Baseline Naive"].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE Random Forest", _fmt_rp_decimal(rf_row["MAE"]), f"Naive: {_fmt_rp_decimal(naive_row['MAE'])}", delta_color="off")
    m2.metric("RMSE Random Forest", _fmt_rp_decimal(rf_row["RMSE"]), f"Naive: {_fmt_rp_decimal(naive_row['RMSE'])}", delta_color="off")
    m3.metric("MAPE Random Forest", f"{rf_row['MAPE']:.2f}%", f"Naive: {naive_row['MAPE']:.2f}%", delta_color="off")
    m4.metric("R² Random Forest", f"{rf_row['R2']:.4f}", f"Naive: {naive_row['R2']:.4f}", delta_color="off")

    st.subheader("Grafik Perkembangan Harga Bawang Putih")
    split_date = split_res.test_df["Tanggal"].iloc[0]
    fig = plot_price_history(raw_sorted, split_date=split_date)
    st.pyplot(fig, use_container_width=True)

    with st.expander("Ringkasan Deskriptif Variabel Dataset"):
        summary_df = raw_sorted[
            ["Harga Bawang Putih", "Curah Hujan", "Jumlah Hari Hujan", "Inflasi"]
        ].describe().T
        summary_df = summary_df[["count", "mean", "min", "50%", "max"]]
        summary_df.columns = ["Jumlah", "Rata-rata", "Minimum", "Median", "Maksimum"]
        st.dataframe(summary_df.style.format("{:,.2f}"), use_container_width=True)


def _render_upload_dataset(raw_sorted: pd.DataFrame) -> None:
    """Halaman 2: Upload dan inspeksi dataset Excel/CSV."""
    st.header("Upload Dataset Penelitian")
    st.write(
        "Unggah file Excel (`.xlsx`) atau CSV (`.csv`) yang berisi variabel penelitian: "
        "**Tanggal**, **Harga Bawang Putih**, **Curah Hujan**, **Jumlah Hari Hujan**, dan **Inflasi**."
    )

    col_dl, col_reset = st.columns([2, 1])
    with col_dl:
        template_bytes = create_template_excel_bytes(load_default_dataset())
        st.download_button(
            label="Unduh Contoh Format Dataset (.xlsx)",
            data=template_bytes,
            file_name="template_dataset_bawang_putih.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with col_reset:
        if not st.session_state["is_default_dataset"]:
            if st.button("Kembalikan ke Dataset Default", use_container_width=True):
                st.session_state["raw_df"] = load_default_dataset()
                st.session_state["dataset_source"] = (
                    "Dataset Penelitian Default (data/dataset_bawang_putih.xlsx)"
                )
                st.session_state["is_default_dataset"] = True
                st.session_state["column_mapping"] = {
                    col: col for col in st.session_state["raw_df"].columns
                }
                st.rerun()

    uploaded_file = st.file_uploader(
        "Pilih file Excel atau CSV",
        type=["xlsx", "xls", "csv"],
        help="Mendukung nama kolom bahasa Indonesia maupun bahasa Inggris seperti pada file dataset penelitian.",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        selected_sheet: str | None = None

        if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = get_excel_sheet_names(file_bytes)
                if len(sheets) > 1:
                    default_idx = sheets.index("Dataset Asli") if "Dataset Asli" in sheets else 0
                    selected_sheet = st.selectbox(
                        "File Excel memiliki beberapa sheet. Pilih sheet dataset:",
                        sheets,
                        index=default_idx,
                    )
                else:
                    selected_sheet = sheets[0]
            except Exception as exc:
                st.error(f"Tidak dapat membaca daftar sheet Excel: {exc}")
                return

        if st.button("Proses & Gunakan Dataset Ini", type="primary"):
            try:
                df_new, col_map, used_sheet = load_uploaded_dataset(
                    file_bytes=file_bytes,
                    filename=uploaded_file.name,
                    sheet_name=selected_sheet,
                )
                st.session_state["raw_df"] = df_new
                sheet_info = f" (Sheet: {used_sheet})" if used_sheet != "-" else ""
                st.session_state["dataset_source"] = f"{uploaded_file.name}{sheet_info}"
                st.session_state["is_default_dataset"] = False
                st.session_state["column_mapping"] = col_map
                st.success(
                    f"Dataset '{uploaded_file.name}' berhasil divalidasi dan dimuat "
                    f"({len(df_new)} baris data)."
                )
                st.rerun()
            except ValueError as err:
                st.error(f"Validasi dataset gagal: {err}")

    st.divider()
    st.subheader("Data yang Sedang Aktif")
    st.caption(f"Sumber saat ini: **{st.session_state['dataset_source']}**")

    if st.session_state.get("column_mapping"):
        map_df = pd.DataFrame(
            [
                {"Variabel Standar": std, "Kolom pada File": orig}
                for std, orig in st.session_state["column_mapping"].items()
            ]
        )
        with st.expander("Pemetaan Kolom yang Terdeteksi"):
            st.dataframe(map_df, use_container_width=True, hide_index=True)

    display_df = raw_sorted.copy()
    display_df["Tanggal"] = display_df["Tanggal"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        display_df.style.format(
            {
                "Harga Bawang Putih": _fmt_rp,
                "Curah Hujan": "{:,.1f}",
                "Jumlah Hari Hujan": "{:,.0f}",
                "Inflasi": "{:.2f}%",
            }
        ),
        use_container_width=True,
        height=430,
    )


def _render_preprocessing(
    raw_sorted: pd.DataFrame,
    df_prep: pd.DataFrame,
    df_dropped: pd.DataFrame,
) -> None:
    """Halaman 3: Tahapan dan tabel hasil preprocessing data."""
    st.header("Preprocessing Data")
    st.markdown(
        """
        <div class="info-box">
            <strong>Tahapan Preprocessing Sesuai Penelitian:</strong><br>
            1. Mengurutkan dataset secara kronologis berdasarkan tanggal.<br>
            2. Membentuk fitur lag-1 harga bulan sebelumnya (<code>X1</code>).<br>
            3. Menggunakan curah hujan (<code>X2</code>), jumlah hari hujan (<code>X3</code>), inflasi (<code>X4</code>), dan nomor bulan (<code>X5</code>).<br>
            4. Menentukan target harga bawang putih bulan berjalan (<code>Y</code>) dan Baseline Naive (<code>X1</code>).<br>
            5. Menghapus baris dengan nilai tidak lengkap akibat proses lag.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Data Awal (Terurut)", f"{len(raw_sorted)} baris")
    c2.metric("Baris Dihapus (Lag NaN)", f"{len(df_dropped)} baris")
    c3.metric("Data Hasil Preprocessing", f"{len(df_prep)} baris")

    with st.expander("Definisi Fitur dan Target"):
        desc_df = pd.DataFrame(
            [{"Variabel": k, "Keterangan": v} for k, v in FEATURE_DESCRIPTIONS.items()]
            + [{"Variabel": "Y", "Keterangan": "Target harga bawang putih bulan berjalan (Rp)"}]
        )
        st.dataframe(desc_df, use_container_width=True, hide_index=True)

    if not df_dropped.empty:
        st.subheader("Baris yang Dihapus Akibat Proses Lag-1")
        dropped_disp = df_dropped.copy()
        dropped_disp["Tanggal"] = dropped_disp["Tanggal"].dt.strftime("%Y-%m-%d")
        st.dataframe(dropped_disp, use_container_width=True, hide_index=True)

    st.subheader("Tabel Hasil Preprocessing")
    prep_disp = df_prep.copy()
    prep_disp["Tanggal"] = prep_disp["Tanggal"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        prep_disp.style.format(
            {
                "X1": _fmt_rp,
                "X2": "{:,.1f}",
                "X3": "{:,.0f}",
                "X4": "{:.2f}",
                "X5": "{:d}",
                "Y": _fmt_rp,
                "Baseline Naive": _fmt_rp,
            }
        ),
        use_container_width=True,
        height=460,
    )


def _render_data_split(split_res: SplitResult) -> None:
    """Halaman 4: Pembagian data training dan testing secara kronologis."""
    st.header("Pembagian Data (Kronologis)")
    if split_res.is_research_split:
        st.success(split_res.note)
    else:
        st.warning(split_res.note)

    train_df = split_res.train_df
    test_df = split_res.test_df

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data Training", f"{len(train_df)} data")
    c2.metric(
        "Periode Training",
        f"{format_bulan_tahun(train_df['Tanggal'].iloc[0])} – {format_bulan_tahun(train_df['Tanggal'].iloc[-1])}",
    )
    c3.metric("Jumlah Data Testing", f"{len(test_df)} data")
    c4.metric(
        "Periode Testing",
        f"{format_bulan_tahun(test_df['Tanggal'].iloc[0])} – {format_bulan_tahun(test_df['Tanggal'].iloc[-1])}",
    )

    fig = plot_split_timeline(train_df, test_df)
    st.pyplot(fig, use_container_width=True)

    tab_train, tab_test = st.tabs(
        [f"Data Training ({len(train_df)} baris)", f"Data Testing ({len(test_df)} baris)"]
    )
    fmt_dict = {
        "X1": _fmt_rp,
        "X2": "{:,.1f}",
        "X3": "{:,.0f}",
        "X4": "{:.2f}",
        "X5": "{:d}",
        "Y": _fmt_rp,
        "Baseline Naive": _fmt_rp,
    }
    with tab_train:
        disp_train = train_df.copy()
        disp_train["Tanggal"] = disp_train["Tanggal"].dt.strftime("%Y-%m-%d")
        st.dataframe(disp_train.style.format(fmt_dict), use_container_width=True, height=400)

    with tab_test:
        disp_test = test_df.copy()
        disp_test["Tanggal"] = disp_test["Tanggal"].dt.strftime("%Y-%m-%d")
        st.dataframe(disp_test.style.format(fmt_dict), use_container_width=True, height=400)


def _render_modeling(split_res: SplitResult, artifacts: ModelingArtifacts) -> None:
    """Halaman 5: Pemodelan Random Forest dan hasil prediksi testing."""
    st.header("Pemodelan Random Forest Regression")

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        st.subheader("Parameter Model")
        param_desc = {
            "n_estimators": "Jumlah pohon keputusan dalam ensemble",
            "max_depth": "Kedalaman maksimum tiap pohon",
            "max_features": "Proporsi fitur kandidat di tiap split (1.0 = seluruh 5 fitur)",
            "bootstrap": "Pengambilan sampel acak dengan pengembalian",
            "random_state": "Seed acak agar hasil dapat direproduksi",
            "min_samples_split": "Minimum sampel untuk membagi node",
            "min_samples_leaf": "Minimum sampel pada node daun",
        }
        param_df = pd.DataFrame(
            [
                {"Parameter": k, "Nilai": str(v), "Keterangan": param_desc[k]}
                for k, v in MODEL_PARAMS.items()
            ]
        )
        st.dataframe(param_df, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Ringkasan Proses Pelatihan Model")
        st.markdown(
            f"""
            1. **Input Pelatihan:** {len(split_res.train_df)} observasi training dengan 5 fitur (`X1`–`X5`) dan target `Y`.
            2. **Bootstrap Sampling:** Model membentuk **{MODEL_PARAMS['n_estimators']} sampel bootstrap** berukuran {len(split_res.train_df)} baris secara acak dengan pengembalian (`random_state={MODEL_PARAMS['random_state']}`).
            3. **Pembentukan Pohon CART:** Setiap pohon dilatih dengan kedalaman maksimum `{MODEL_PARAMS['max_depth']}` menggunakan seluruh 5 fitur kandidat (`max_features={MODEL_PARAMS['max_features']}`) untuk meminimalkan kuadrat galat (MSE).
            4. **Ensemble Averaging:** Prediksi akhir Random Forest pada {len(split_res.test_df)} data testing dihitung sebagai **rata-rata prediksi dari seluruh {MODEL_PARAMS['n_estimators']} pohon**.
            """
        )
        st.success(
            f"Pelatihan selesai: {len(artifacts.model_eval.estimators_)} pohon keputusan terbentuk "
            f"dan menghasilkan {len(artifacts.comparison_df)} prediksi data testing."
        )

    st.subheader("Hasil Prediksi Random Forest pada Data Testing")
    pred_disp = artifacts.comparison_df[
        [
            "Bulan",
            "Harga Aktual (Rp)",
            "Prediksi Random Forest (Rp)",
            "Prediksi Baseline Naive (Rp)",
            "Error Absolut RF (Rp)",
        ]
    ].copy()
    st.dataframe(
        pred_disp.style.format(
            {
                "Harga Aktual (Rp)": _fmt_rp,
                "Prediksi Random Forest (Rp)": _fmt_rp_decimal,
                "Prediksi Baseline Naive (Rp)": _fmt_rp,
                "Error Absolut RF (Rp)": _fmt_rp_decimal,
            }
        ),
        use_container_width=True,
        height=420,
    )

    with st.expander("Lihat Prediksi Individual 100 Pohon (Ensemble Averaging)"):
        st.caption(
            "Menampilkan 5 pohon pertama, pohon ke-100, dan hasil rata-rata seluruh 100 pohon pada data testing."
        )
        preview_cols = [
            "Bulan Uji",
            "Pohon 1",
            "Pohon 2",
            "Pohon 3",
            "Pohon 4",
            "Pohon 5",
            "Pohon 100",
            "Rata-rata 100 Pohon (RF)",
        ]
        st.dataframe(
            artifacts.tree_predictions_df[preview_cols].style.format(
                {col: _fmt_rp_decimal for col in preview_cols if col != "Bulan Uji"}
            ),
            use_container_width=True,
        )


def _render_tree_visualization(split_res: SplitResult, artifacts: ModelingArtifacts) -> None:
    """Halaman 6: Visualisasi 3 pohon pertama dari Random Forest."""
    st.header("Visualisasi 3 Pohon Keputusan Pertama")
    st.info(
        "Visualisasi tiga pohon pertama ini hanya bertujuan membantu menjelaskan cara kerja algoritma "
        "Random Forest dalam memisahkan fitur dan batas nilai (threshold). **Hasil prediksi utama "
        "tetap menggunakan rata-rata prediksi seluruh 100 pohon.**"
    )

    tabs = st.tabs(["Pohon 1 (Estimator #1)", "Pohon 2 (Estimator #2)", "Pohon 3 (Estimator #3)"])
    for idx, tab in enumerate(tabs):
        with tab:
            estimator = artifacts.model_eval.estimators_[idx]
            tree_num = idx + 1
            tree_struct = extract_tree_structure(estimator)
            leaf_count = int((tree_struct["Tipe Node"] == "Daun").sum())
            split_count = int((tree_struct["Tipe Node"] == "Split").sum())

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Node", f"{len(tree_struct)} node")
            c2.metric("Node Pemisahan (Split)", f"{split_count} node")
            c3.metric("Node Daun (Leaf)", f"{leaf_count} daun")

            fig = plot_decision_tree(estimator, tree_num)
            st.pyplot(fig, use_container_width=True)

            st.subheader(f"Struktur Node Pohon {tree_num}")
            st.dataframe(
                tree_struct.style.format(
                    {
                        "Nilai Batas (Threshold)": lambda v: "-" if pd.isna(v) else f"{v:,.2f}",
                        "Left Child": lambda v: "-" if pd.isna(v) else f"{int(v)}",
                        "Right Child": lambda v: "-" if pd.isna(v) else f"{int(v)}",
                        "Nilai Prediksi Node (Rp)": _fmt_rp_decimal,
                    }
                ),
                use_container_width=True,
                height=340,
                hide_index=True,
            )

            with st.expander(f"Penelusuran Jalur Keputusan Data Testing pada Pohon {tree_num}"):
                paths_df = extract_tree_test_paths(estimator, split_res.test_df)
                st.dataframe(
                    paths_df.style.format(
                        {
                            "Harga Aktual (Rp)": _fmt_rp,
                            "Prediksi Pohon (Rp)": _fmt_rp_decimal,
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_evaluation(artifacts: ModelingArtifacts) -> None:
    """Halaman 7: Evaluasi model, perbandingan baseline Naive, dan validasi acuan Excel."""
    st.header("Evaluasi Model dan Perbandingan Baseline Naive")

    st.subheader("Metrik Evaluasi (Dihitung Langsung oleh Python)")
    metrics_disp = artifacts.metrics_df.copy()
    st.dataframe(
        metrics_disp.style.format(
            {
                "MAE": _fmt_rp_decimal,
                "RMSE": _fmt_rp_decimal,
                "MAPE": "{:.4f}%",
                "R2": "{:.6f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    rf_m = metrics_disp.loc[metrics_disp["Model"] == "Random Forest"].iloc[0]
    nv_m = metrics_disp.loc[metrics_disp["Model"] == "Baseline Naive"].iloc[0]

    if rf_m["RMSE"] < nv_m["RMSE"] and rf_m["MAE"] < nv_m["MAE"]:
        st.success(
            f"Pada data uji ini, Random Forest mengungguli Baseline Naive dengan MAE "
            f"{_fmt_rp_decimal(rf_m['MAE'])} vs {_fmt_rp_decimal(nv_m['MAE'])} dan R² {rf_m['R2']:.4f}."
        )
    else:
        st.warning(
            f"Catatan Interpretasi Objektif: Pada data uji ini, **Baseline Naive** memperoleh galat lebih rendah "
            f"(MAE {_fmt_rp_decimal(nv_m['MAE'])}, RMSE {_fmt_rp_decimal(nv_m['RMSE'])}, MAPE {nv_m['MAPE']:.2f}%, R² {nv_m['R2']:.4f}) "
            f"dibandingkan **Random Forest** (MAE {_fmt_rp_decimal(rf_m['MAE'])}, RMSE {_fmt_rp_decimal(rf_m['RMSE'])}, "
            f"MAPE {rf_m['MAPE']:.2f}%, R² {rf_m['R2']:.4f}). Hal ini terjadi karena sifat autokorelasi bulanan harga "
            "bawang putih yang sangat kuat (`X1`) serta keterbatasan kemampuan pohon keputusan dalam melakukan ekstrapolasi "
            "di luar rentang data training."
        )

    st.subheader("Grafik Perbandingan Harga Aktual vs Hasil Prediksi")
    fig = plot_actual_vs_predictions(artifacts.comparison_df)
    st.pyplot(fig, use_container_width=True)

    st.subheader("Tabel Perbandingan per Bulan Uji")
    comp_disp = artifacts.comparison_df.drop(columns=["Tanggal"]).copy()
    st.dataframe(
        comp_disp.style.format(
            {
                "Harga Aktual (Rp)": _fmt_rp,
                "Prediksi Random Forest (Rp)": _fmt_rp_decimal,
                "Prediksi Baseline Naive (Rp)": _fmt_rp,
                "Error Absolut RF (Rp)": _fmt_rp_decimal,
                "Error Absolut Naive (Rp)": _fmt_rp,
                "APE RF (%)": "{:.2f}%",
                "APE Naive (%)": "{:.2f}%",
            }
        ),
        use_container_width=True,
        height=440,
        hide_index=True,
    )

    # Validasi dengan file Excel penelitian
    st.divider()
    st.subheader("Validasi Terhadap File Excel Hasil Perhitungan Penelitian")
    ref_data = load_reference_excel_validation()
    if ref_data is None:
        st.info("File Excel acuan penelitian tidak ditemukan di repositori untuk perbandingan silang.")
    else:
        st.caption(f"File acuan: `{ref_data['path']}`")
        if not st.session_state["is_default_dataset"]:
            st.info(
                "Anda sedang menggunakan dataset unggahan baru, sehingga hasil model dihitung dari dataset tersebut "
                "dan tidak dimanipulasi agar sama dengan Excel acuan penelitian."
            )

        val_rows = []
        for model_name in ["Random Forest", "Baseline Naive"]:
            py_row = metrics_disp.loc[metrics_disp["Model"] == model_name].iloc[0]
            ex_row = ref_data["evaluasi"].get(model_name, {})
            for metric_key, metric_label in [
                ("MAE", "MAE"),
                ("RMSE", "RMSE"),
                ("MAPE", "MAPE (%)"),
                ("R2", "R²"),
            ]:
                py_val = float(py_row[metric_key])
                ex_val = float(ex_row.get(metric_key, float("nan")))
                val_rows.append(
                    {
                        "Model": model_name,
                        "Metrik": metric_label,
                        "Hasil Python (Model Aktif)": py_val,
                        "Acuan Excel Penelitian": ex_val,
                        "Selisih Absolut": abs(py_val - ex_val),
                    }
                )
        val_df = pd.DataFrame(val_rows)
        st.dataframe(
            val_df.style.format(
                {
                    "Hasil Python (Model Aktif)": "{:,.6f}",
                    "Acuan Excel Penelitian": "{:,.6f}",
                    "Selisih Absolut": "{:,.8f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


def _render_feature_importance(artifacts: ModelingArtifacts) -> None:
    """Halaman 8: Feature Importance X1-X5."""
    st.header("Feature Importance (Tingkat Kepentingan Variabel)")
    st.write(
        "Menunjukkan seberapa besar kontribusi masing-masing fitur (`X1`–`X5`) dalam menurunkan "
        "ketidakmurnian (impure/MSE) pada seluruh 100 pohon Random Forest."
    )

    fi_df = artifacts.feature_importance_df.copy()
    fig = plot_feature_importance(fi_df)
    st.pyplot(fig, use_container_width=True)

    st.subheader("Tabel Kontribusi Masing-Masing Variabel")
    st.dataframe(
        fi_df.style.format(
            {
                "Importance": "{:.6f}",
                "Persentase (%)": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    top_feat = fi_df.iloc[0]
    st.info(
        f"Variabel paling dominan adalah **{top_feat['Variabel']} ({top_feat['Keterangan']})** "
        f"dengan kontribusi sebesar **{top_feat['Persentase (%)']:.2f}%**."
    )


def _render_forecast_2024(raw_sorted: pd.DataFrame, artifacts: ModelingArtifacts) -> None:
    """Halaman 9: Prediksi Harga Tahun 2024 (Januari–Desember 2024)."""
    forecast_year = artifacts.forecast_year
    st.header(f"Prediksi Harga Bawang Putih Tahun {forecast_year}")

    st.warning(
        f"**Catatan Penting (Proyeksi Bersyarat):** Belum terdapat data aktual untuk tahun {forecast_year}. "
        f"Nilai **Curah Hujan (`X2`)**, **Jumlah Hari Hujan (`X3`)**, dan **Inflasi (`X4`)** pada tabel di bawah "
        f"merupakan **asumsi berdasarkan rata-rata historis bulan kalender yang sama dari tahun {artifacts.historical_years_label}**, "
        f"bukan data aktual tahun {forecast_year}. "
        f"Model Random Forest dilatih ulang menggunakan seluruh data berlabel sampai {format_bulan_tahun(artifacts.last_actual_date)}."
    )

    st.markdown(
        f"""
        - **X1 Januari {forecast_year}:** Menggunakan harga aktual terakhir ({format_bulan_tahun(artifacts.last_actual_date)}: **{_fmt_rp(artifacts.last_actual_price)}**).
        - **X1 Februari–Desember {forecast_year}:** Menggunakan hasil prediksi bulan sebelumnya (*recursive forecasting*).
        - **X2, X3, X4:** Rata-rata historis pada bulan kalender yang sama ({artifacts.historical_years_label}).
        - **X5:** Nomor bulan (1–12).
        """
    )

    f_df = artifacts.forecast_2024_df.copy()
    c1, c2, c3 = st.columns(3)
    c1.metric(
        f"Rata-rata Prediksi {forecast_year}",
        _fmt_rp_decimal(f_df["Prediksi Harga (Rp)"].mean()),
    )
    max_row = f_df.loc[f_df["Prediksi Harga (Rp)"].idxmax()]
    min_row = f_df.loc[f_df["Prediksi Harga (Rp)"].idxmin()]
    c2.metric("Prediksi Tertinggi", _fmt_rp_decimal(max_row["Prediksi Harga (Rp)"]), max_row["Bulan"])
    c3.metric("Prediksi Terendah", _fmt_rp_decimal(min_row["Prediksi Harga (Rp)"]), min_row["Bulan"])

    fig = plot_forecast_2024(raw_sorted, f_df, forecast_year)
    st.pyplot(fig, use_container_width=True)

    st.subheader(f"Tabel Hasil Prediksi Januari–Desember {forecast_year}")
    disp_f = f_df.drop(columns=["Tanggal"]).copy()
    st.dataframe(
        disp_f.style.format(
            {
                "X1 Harga Bulan Sebelumnya (Rp)": _fmt_rp_decimal,
                "X2 Curah Hujan Asumsi (mm)": "{:,.2f}",
                "X3 Hari Hujan Asumsi": "{:,.2f}",
                "X4 Inflasi Asumsi (%)": "{:.4f}%",
                "X5 Nomor Bulan": "{:d}",
                "Prediksi Harga (Rp)": _fmt_rp_decimal,
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    export_bytes = create_template_excel_bytes(disp_f)
    st.download_button(
        label=f"Unduh Hasil Prediksi {forecast_year} (.xlsx)",
        data=export_bytes,
        file_name=f"prediksi_harga_bawang_putih_{forecast_year}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    ref_data = load_reference_excel_validation()
    if ref_data is not None and forecast_year == 2024:
        with st.expander("Perbandingan Prediksi 2024 dengan File Excel Acuan"):
            merged = f_df[["Tanggal", "Bulan", "Prediksi Harga (Rp)"]].merge(
                ref_data["prediksi_2024"], on="Tanggal", how="inner"
            )
            merged["Selisih Absolut (Rp)"] = (
                merged["Prediksi Harga (Rp)"] - merged["Prediksi Harga 2024 (Excel)"]
            ).abs()
            st.dataframe(
                merged.drop(columns=["Tanggal"]).style.format(
                    {
                        "Prediksi Harga (Rp)": _fmt_rp_decimal,
                        "Prediksi Harga 2024 (Excel)": _fmt_rp_decimal,
                        "Selisih Absolut (Rp)": "{:,.6f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )


def main() -> None:
    """Titik masuk utama aplikasi Streamlit."""
    _init_session_state()
    raw_sorted, df_prep, df_dropped, split_res, artifacts = _run_pipeline_cached(
        st.session_state["raw_df"]
    )
    selected_menu = _render_sidebar(raw_sorted, df_prep)

    if selected_menu == "Dashboard":
        _render_dashboard(raw_sorted, df_prep, split_res, artifacts)
    elif selected_menu == "Upload Dataset":
        _render_upload_dataset(raw_sorted)
    elif selected_menu == "Preprocessing":
        _render_preprocessing(raw_sorted, df_prep, df_dropped)
    elif selected_menu == "Pembagian Data":
        _render_data_split(split_res)
    elif selected_menu == "Pemodelan Random Forest":
        _render_modeling(split_res, artifacts)
    elif selected_menu == "Visualisasi Pohon":
        _render_tree_visualization(split_res, artifacts)
    elif selected_menu == "Evaluasi Model":
        _render_evaluation(artifacts)
    elif selected_menu == "Feature Importance":
        _render_feature_importance(artifacts)
    elif selected_menu == "Prediksi Tahun 2024":
        _render_forecast_2024(raw_sorted, artifacts)


if __name__ == "__main__":
    main()
