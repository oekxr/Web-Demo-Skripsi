import altair as alt
import pandas as pd
import streamlit as st


ALGORITHMS = {"XGBoost": "XGBoost", "RandomForest": "Random Forest", "LinearSVM": "Linear SVM"}
SCENARIOS = {
    "snapshot__original": "Tanpa resampling",
    "snapshot__SMOTENC": "Dengan SMOTENC",
    "no_channel_stats__original": "Tanpa statistik kanal",
}
METRICS = {"average_precision": "AP", "precision": "Presisi", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
CELLS = {
    "TN": "video tidak viral yang diprediksi tidak viral",
    "FP": "video tidak viral yang diprediksi viral",
    "FN": "video viral yang diprediksi tidak viral",
    "TP": "video viral yang diprediksi viral",
}
BLOCKS = {
    "channel_snapshot": "Statistik kanal", "description": "Deskripsi", "duration": "Durasi",
    "publication_time": "Waktu publikasi", "tags": "Tag", "title": "Judul",
}
STEPS = [
    ("Pengumpulan Data", "Metadata diambil melalui YouTube Data API v3. Pengumpulan dimulai dari 38 kanal awal dan 194 kanal hasil pencarian kata kunci. Berkas gabungan berisi 38.963 video."),
    ("Pemeriksaan Awal Data", "Periksa kelengkapan kolom, tipe data, dan duplikasi sebelum menerapkan aturan pembersihan."),
    ("Pembersihan Data", "Sesuaikan tipe data dan saring rekaman yang tidak memenuhi syarat analisis. Data analisis mencakup 38.929 video dari 218 kanal."),
    ("Penentuan Label dan Penyiapan Fitur", "Video berlabel viral jika z-score log penayangan dan log jumlah interaksi sama-sama lebih dari 2,0 dalam kanalnya. Ada 712 video berlabel viral. Model memakai 12 fitur metadata."),
    ("Pembagian Data Berdasarkan Kanal", "Setiap kanal hanya muncul pada satu bagian. Data fit memuat 19.573 video, kalibrasi 4.968, pemilihan ambang 6.749, dan uji 7.639."),
    ("Pelatihan dan Pemilihan Model", "Bandingkan XGBoost, Random Forest, dan Linear SVM. Pilih hiperparameter berdasarkan AP validasi silang lima lipatan yang dikelompokkan berdasarkan kanal. Pada skenario terkait, SMOTENC hanya diterapkan pada bagian pelatihan."),
    ("Kalibrasi Probabilitas", "Kalibrasi sigmoid dilakukan pada data kalibrasi yang terpisah setelah model selesai dilatih."),
    ("Penentuan Ambang Keputusan", "Pilih ambang dengan F1 kelas viral tertinggi pada data pemilihan ambang. Gunakan ambang tersebut pada evaluasi data uji."),
    ("Evaluasi Model", "Gunakan AP untuk membandingkan pemeringkatan. Laporkan presisi, recall, F1, dan confusion matrix pada ambang terpilih. Estimasi ketidakpastian memakai 1.000 bootstrap berdasarkan kanal."),
    ("Analisis Hasil dan Penarikan Kesimpulan", "Bandingkan skenario tanpa dan dengan SMOTENC, periksa hasil tanpa statistik kanal, dan lihat perubahan AP setelah setiap blok atribut diacak."),
]
FEATURE_GROUPS = {
    "Atribut video": "Durasi, panjang judul, panjang deskripsi, jumlah tag, keberadaan deskripsi, dan keberadaan tag.",
    "Waktu publikasi": "Umur untuk model terhadap acuan 1 Januari 2026 UTC dengan minimum satu hari, bulan unggah, dan hari unggah.",
    "Statistik kanal": "Jumlah pelanggan, total penayangan kanal, dan jumlah video kanal.",
}
REPOSITORY = "https://github.com/oekxr/lampiran-klasifikasi-viralitas-youtube"


def id_number(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def decimal(value: float, precision: int = 4) -> str:
    return f"{value:.{precision}f}".replace(".", ",")


def evaluation_curve(details: dict, algorithm: str, prevalence: float) -> None:
    curve = st.segmented_control(
        "Jenis kurva", ["Precision–Recall", "ROC"], default="Precision–Recall",
        required=True, label_visibility="collapsed", key="eval_curve",
    )
    precision_recall = curve == "Precision–Recall"
    kind = "pr" if precision_recall else "roc"
    x_label, y_label = ("Recall", "Presisi") if precision_recall else ("False positive rate", "True positive rate")
    y_limit = 0.2 if precision_recall else 1
    baseline_name = f"Prevalensi uji {decimal(prevalence * 100, 2)}%" if precision_recall else "Tebakan acak"
    points = pd.DataFrame(details[kind], columns=["x", "y"]).assign(sequence=lambda frame: frame.index)
    axes = {
        "x": alt.X("x:Q", title=x_label, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%", tickCount=5)),
        "y": alt.Y("y:Q", title=y_label, scale=alt.Scale(domain=[0, y_limit]), axis=alt.Axis(format=".0%", tickCount=5)),
    }
    main = alt.Chart(points).mark_line(
        color="#b91c31", strokeWidth=2, clip=True, interpolate="step-before" if precision_recall else "linear",
    ).encode(**axes, order="sequence:Q")
    reference = pd.DataFrame({"x": [0, 1], "y": [prevalence, prevalence] if precision_recall else [0, 1]})
    baseline = alt.Chart(reference).mark_line(color="#677a95", strokeDash=[5, 4], strokeWidth=1.5).encode(**axes)
    st.altair_chart(
        (baseline + main).properties(height=190), width="stretch", theme=None,
        alt=f"Kurva {curve} untuk {algorithm}. Garis putus-putus menunjukkan {baseline_name}.",
    )
    st.caption(f"{algorithm} · Garis putus-putus {baseline_name}")
    if precision_recall:
        st.caption("Presisi ditampilkan pada rentang 0–20% untuk memperjelas perbandingan dengan prevalensi kelas viral.")


def confusion_matrix(row: pd.Series, algorithm: str) -> None:
    st.caption(f"{algorithm} · Ambang keputusan {decimal(row['threshold'] * 100)}%")
    st.html(f"""
    <table class="lab-matrix">
        <thead><tr><th scope="col">Aktual</th><th scope="col">Pred. Tidak viral</th><th scope="col">Pred. Viral</th></tr></thead>
        <tbody>
            <tr><th scope="row">Tidak viral</th><td><strong>{id_number(row['tn'])}</strong><span>TN</span></td>
                <td class="lab-error-cell"><strong>{id_number(row['fp'])}</strong><span>FP</span></td></tr>
            <tr><th scope="row">Viral</th><td class="lab-error-cell"><strong>{id_number(row['fn'])}</strong><span>FN</span></td>
                <td><strong>{id_number(row['tp'])}</strong><span>TP</span></td></tr>
        </tbody>
    </table>
    """)
    cell = st.segmented_control("Lihat arti nilai", list(CELLS), default="FP", required=True, key="eval_cell")
    st.caption(f"{id_number(row[cell.lower()])} {CELLS[cell]}.")


def show_permutation(effects: list[dict]) -> None:
    with st.expander("Kepentingan Blok Atribut"):
        if not effects:
            st.caption("Hasil pengacakan blok atribut tersedia pada skenario tanpa resampling dengan statistik kanal.")
            return
        st.caption("Δ AP mengukur penurunan Average Precision setelah satu blok atribut diacak.")
        frame = pd.DataFrame(effects)
        for title, code in [("Dalam kanal", "within_channel"), ("Antarkanal", "between_channels")]:
            group = frame.loc[frame["permutation"].eq(code)].sort_values("mean", ascending=False)
            st.markdown(f"**{title}**")
            st.table(pd.DataFrame({
                "Blok atribut": group["block"].map(BLOCKS),
                "Δ AP": group["mean"].map(lambda value: decimal(value, 6)),
            }), hide_index=True)


def show_evaluation(metrics: pd.DataFrame, details: dict, manifest: dict) -> None:
    st.title("Evaluasi Model")
    st.caption(
        f"{id_number(manifest['analysis_videos'])} video analisis · "
        f"{id_number(manifest['test_videos'])} video uji · "
        f"{id_number(manifest['test_positives'])} berlabel viral di data uji"
    )
    prevalence = manifest["test_positives"] / manifest["test_videos"]
    with st.container(border=True, gap="xsmall", key="lab_panel_metrics"):
        st.subheader("Perbandingan Algoritma")
        control, context = st.columns([1, 1], vertical_alignment="center")
        scenario = control.selectbox("Skenario", list(SCENARIOS), format_func=SCENARIOS.__getitem__, key="eval_scenario")
        context.caption(f"AP pembanding skor konstan {decimal(prevalence)}")
        names = [f"{algorithm}__{scenario}" for algorithm in ALGORITHMS]
        subset = metrics.loc[names, list(METRICS)].rename(columns=METRICS)
        comparisons = subset.map(decimal)
        comparisons.insert(0, "Model", list(ALGORITHMS.values()))
        st.table(comparisons, hide_index=True)
        st.caption("Random Forest tanpa resampling dipilih berdasarkan AP validasi silang. Pada data uji, AP tertinggi dicapai XGBoost tanpa resampling.")
    selected = st.segmented_control(
        "Model untuk Confusion Matrix dan Kurva", list(ALGORITHMS), format_func=ALGORITHMS.__getitem__,
        default="RandomForest", required=True, key="eval_model",
    )
    name = f"{selected}__{scenario}"
    with st.container(key="lab_evaluation"):
        matrix, plot = st.columns(2, gap="small")
        with matrix, st.container(border=True, gap="xsmall", key="lab_panel_matrix"):
            st.subheader("Confusion Matrix")
            confusion_matrix(metrics.loc[name], ALGORITHMS[selected])
        with plot, st.container(border=True, gap="xsmall", key="lab_panel_curve"):
            st.subheader("Kurva Evaluasi")
            if name in details:
                evaluation_curve(details[name], ALGORITHMS[selected], prevalence)
            else:
                st.info("Kurva belum tersedia. Sertakan data evaluation_details.json dari hasil eksperimen.")
    if name in details:
        show_permutation(details[name]["permutation"])


def show_methodology() -> None:
    st.title("Metodologi")
    st.caption("Dari pengumpulan data sampai penarikan kesimpulan.")
    with st.container(key="lab_method"):
        navigation, content = st.columns([5, 7], gap="small")
        with navigation, st.container(border=True, gap="xsmall", key="lab_panel_steps"):
            st.subheader("Alur Penelitian")
            step = st.radio(
                "Tahap penelitian", range(len(STEPS)), format_func=lambda index: f"{index + 1}. {STEPS[index][0]}",
                label_visibility="collapsed", key="method_step",
            )
        with content:
            with st.container(border=True, gap="xsmall", key="lab_panel_step"):
                st.subheader(STEPS[step][0])
                st.write(STEPS[step][1])
            with st.expander("Kamus 12 Fitur Model"):
                for title, description in FEATURE_GROUPS.items():
                    st.markdown(f"**{title}**")
                    st.write(description)
            with st.container(border=True, gap="xsmall", key="lab_panel_profile"):
                st.subheader("Tentang Penelitian")
                st.markdown("**Wisnu Nugroho**")
                st.caption("Informatika · Universitas AMIKOM Yogyakarta")
                st.link_button("Repositori Penelitian", REPOSITORY)
