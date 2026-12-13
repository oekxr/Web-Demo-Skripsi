"""Panel metadata, hasil prediksi, dan konteks evaluasi penelitian."""

from html import escape

import pandas as pd
import streamlit as st

from demo_core import FEATURE_DATE, SNAPSHOT_DATE


CLASS_NAMES = {0: "Tidak viral", 1: "Viral"}
MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
WEEKDAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def id_number(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def decimal(value: float, precision: int = 4) -> str:
    return f"{value:.{precision}f}".replace(".", ",")


def date_text(published_at: str) -> str:
    months = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    published = pd.Timestamp(published_at)
    return f"{published.day} {months[published.month - 1]} {published.year}"


def age_at_check(published_at: str, checked_at: str) -> str:
    published = pd.to_datetime(published_at, utc=True, errors="coerce")
    checked = pd.to_datetime(checked_at, utc=True, errors="coerce")
    if pd.isna(published) or pd.isna(checked):
        return "Tidak tersedia"
    elapsed = checked - published
    if elapsed < pd.Timedelta(0):
        return "Belum terbit saat diperiksa"
    total_minutes = int(elapsed.total_seconds() // 60)
    days, remainder = divmod(total_minutes, 24 * 60)
    hours, minutes = divmod(remainder, 60)
    if days:
        return f"{id_number(days)} hari" + (f" {hours} jam" if hours else "")
    if hours:
        return f"{hours} jam" + (f" {minutes} menit" if minutes else "")
    return f"{minutes} menit" if minutes else "Kurang dari 1 menit"


def video_header(record: dict | pd.Series) -> None:
    seconds = int(record["duration_seconds"])
    time_text = f"{seconds // 60} menit {seconds % 60} detik"
    title = escape(str(record["title"]))
    details = escape(f"{record['channel_title']} · {date_text(record['published_at'])} · {time_text}")
    age_line = ""
    if "checked_at" in record:
        age = escape(age_at_check(record["published_at"], record["checked_at"]))
        age_line = f"<p><strong>Usia saat diperiksa</strong> · {age}</p>"
    st.html(f'<div class="lab-video"><h3>{title}</h3><p>{details}</p>{age_line}</div>')


def feature_value(value, unit: str = "") -> str:
    if pd.isna(value):
        return "Tidak tersedia"
    formatted = id_number(int(value)) if float(value).is_integer() else decimal(float(value), 2)
    return f"{formatted} {unit}".strip()


def show_metadata(record: dict | pd.Series, features: pd.Series, source: str) -> None:
    groups = [
        ("Video", [
            ("Durasi", feature_value(features["duration_seconds"], "detik")),
            ("Panjang judul", feature_value(features["title_length"], "karakter")),
            ("Panjang deskripsi", feature_value(features["description_length"], "karakter")),
            ("Jumlah tag", feature_value(features["tag_count"])),
            ("Ada deskripsi", "Ya" if features["has_description"] else "Tidak"),
            ("Ada tag", "Ya" if features["has_tags"] else "Tidak"),
        ]),
        ("Waktu Publikasi", [
            ("Usia video pada model", feature_value(features["video_age_days"], "hari")),
            ("Bulan unggah", MONTHS[int(features["publish_month"]) - 1]),
            ("Hari unggah", WEEKDAYS[int(features["publish_dayofweek"])]),
        ]),
        ("Kanal", [
            ("Jumlah subscriber", feature_value(features["channel_subscriber_count"])),
            ("Penayangan kanal", feature_value(features["channel_total_views"])),
            ("Jumlah video kanal", feature_value(features["channel_video_count"])),
        ]),
    ]
    group_markup = []
    for title, entries in groups:
        rows = "".join(
            f'<div class="lab-feature-row"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'
            for label, value in entries
        )
        group_markup.append(f'<section class="lab-feature-group"><h4>{escape(title)}</h4><dl>{rows}</dl></section>')
    video_header(record)
    with st.expander("Lihat 12 fitur model"):
        st.caption(source)
        st.html('<div class="lab-feature-grid">' + "".join(group_markup) + "</div>")
        st.caption("Usia video dihitung terhadap 1 Januari 2026 UTC dalam hari penuh, dengan nilai minimum satu hari.")


def show_channel_history(baseline: pd.Series) -> None:
    with st.container(gap="xsmall", key="lab_history"):
        st.subheader("Acuan Historis Kanal")
        st.text(str(baseline["channel_title"]).strip())
        st.caption(
            f"{SNAPSHOT_DATE} · {id_number(int(baseline['video_count']))} video dalam sampel · "
            f"{id_number(int(baseline['viral_count']))} berlabel viral"
        )
        rows = "".join(
            f'<tr><td>{label}</td><td class="lab-number">{decimal(float(baseline["mean_log_" + name]))}</td>'
            f'<td class="lab-number">{decimal(float(baseline["sd_log_" + name]))}</td></tr>'
            for name, label in (("views", "ln(1 + penayangan)"), ("interactions", "ln(1 + suka + komentar)"))
        )
        st.html(
            '<div class="lab-table"><table><thead><tr><th scope="col">Ukuran pada skala log</th>'
            '<th scope="col">Rata-rata</th><th scope="col">Simpangan baku</th></tr></thead><tbody>'
            + rows + "</tbody></table></div>"
        )
        st.caption("Statistik terkini dibandingkan dengan sampel historis dari kanal yang sama.")


def status_badge(label: int | None) -> str:
    name = CLASS_NAMES.get(label, "Tidak tersedia")
    style = " viral" if label == 1 else ""
    symbol = {0: "−", 1: "✓"}.get(label, "·")
    return f'<strong class="lab-status{style}"><span class="lab-symbol" aria-hidden="true">{symbol}</span>{name}</strong>'


def show_model_evaluation(result: dict | None) -> None:
    if result is None:
        return

    predicted_viral = int(result["tp"] + result["fp"])
    total = int(predicted_viral + result["fn"] + result["tn"])
    prevalence = (result["tp"] + result["fn"]) / total
    st.caption(
        f"Pada {id_number(total)} video uji, {id_number(int(result['tp']))} dari "
        f"{id_number(predicted_viral)} prediksi viral sesuai dengan label penelitian. "
        f"Presisi {decimal(result['precision'] * 100, 2)}%, "
        f"recall {decimal(result['recall'] * 100, 2)}%, "
        f"Average Precision (AP) {decimal(result['average_precision'])}, "
        f"dan proporsi video berlabel viral {decimal(prevalence * 100, 2)}%."
    )
    with st.expander("Rincian evaluasi data uji 2020–2025"):
        st.html(f"""
            <div class="lab-table"><table>
                <caption>Matriks kebingungan pada data uji</caption>
                <thead><tr><th scope="col">Label penelitian</th><th scope="col">Prediksi tidak viral</th>
                <th scope="col">Prediksi viral</th></tr></thead>
                <tbody>
                    <tr><th scope="row">Tidak viral</th><td>{id_number(int(result["tn"]))}</td><td>{id_number(int(result["fp"]))}</td></tr>
                    <tr><th scope="row">Viral</th><td>{id_number(int(result["fn"]))}</td><td>{id_number(int(result["tp"]))}</td></tr>
                </tbody>
            </table></div>
        """)


def prediction_panel(
    probability: float | None = None, prediction: int | None = None, label: int | None = None,
    threshold: float = 0, label_title: str = "", prediction_source: str = "", reference_source: str = "", *, evaluation: dict | None = None,
    exploratory: bool = False,
) -> None:
    heading = (
        '<h2>Hasil Klasifikasi</h2>'
        '<p class="lab-note">Random Forest · tanpa penyeimbangan ulang kelas</p>'
    )
    if not label_title:
        st.html(
            f'<section class="lab-scorecard" aria-label="Hasil klasifikasi">{heading}'
            '<p class="lab-note lab-empty">Tentukan sumber video dan pilih Lihat Prediksi.</p></section>'
        )
        return
    context = (
        '<p class="lab-live-context"><strong>Analisis eksploratif</strong> · Kinerja model pada video terbaru belum diukur.</p>'
        if exploratory else ""
    )
    gauge = ""
    if probability is not None:
        scale = next((limit for limit in (0.10, 0.20, 0.50) if max(probability, threshold) <= limit), 1.0)
        gauge = f"""
            <div class="lab-bar" aria-hidden="true">
                <span class="lab-fill" style="width:{probability / scale:.2%}"></span>
                <span class="lab-mark" style="left:{threshold / scale:.2%}"></span>
            </div>
            <div class="lab-line lab-scale">
                <span class="lab-number">0%</span>
                <span>Ambang keputusan <strong class="lab-number">{decimal(threshold * 100)}%</strong></span>
                <span class="lab-number">{scale:.0%}</span>
            </div>
        """
    score = f"{decimal(probability * 100, 3)}%" if probability is not None else "Tidak tersedia"
    warning = label is not None and prediction is not None and prediction != label
    tone = " warning" if warning else ""
    symbol = "!" if warning else "·"
    if probability is None:
        feedback = "Model untuk prediksi dari metadata terkini belum tersedia."
    elif label is None:
        feedback = "Penentuan status terhadap acuan kanal memerlukan jumlah penayangan, suka, dan komentar."
    elif not warning:
        feedback = "Prediksi sesuai dengan hasil pembanding."
        tone = " match"
        symbol = "✓"
    elif not exploratory and prediction == 1:
        feedback = "Positif palsu · Model memprediksi viral pada video berlabel tidak viral."
    elif not exploratory:
        feedback = "Negatif palsu · Model memprediksi tidak viral pada video berlabel viral."
    else:
        feedback = "Prediksi berbeda dari status terhadap acuan historis kanal saat diperiksa."
    st.html(f"""
        <section class="lab-scorecard" aria-label="Hasil klasifikasi" aria-live="polite">
            {heading}
            {context}
            <div class="lab-result-pair">
                <div><p class="lab-note">Prediksi Model</p>{status_badge(prediction)}</div>
                <div><p class="lab-note">{escape(label_title)}</p>{status_badge(label)}</div>
            </div>
            <p class="lab-note">{escape(reference_source)}</p>
            <div class="lab-score-line"><p class="lab-note">Probabilitas kelas viral</p><p class="lab-score">{score}</p></div>
            {gauge}
            <p class="lab-feedback{tone}"><span class="lab-symbol" aria-hidden="true">{symbol}</span>{feedback}</p>
            <p class="lab-note">{escape(prediction_source)}</p>
        </section>
    """)
    show_model_evaluation(evaluation)


def show_label_scores(title: str, views: float, interactions: float, label_threshold: float) -> None:
    st.html(f"""
        <section class="lab-label-details">
            <h3>{escape(title)}</h3>
            <p>z-score penayangan <strong class="lab-number">{decimal(views, 3)}</strong> · z-score interaksi <strong class="lab-number">{decimal(interactions, 3)}</strong></p>
            <p>Kedua nilai harus lebih dari <strong class="lab-number">{decimal(label_threshold, 1)}</strong> agar video tergolong viral.</p>
        </section>
    """)
