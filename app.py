"""Prototipe aplikasi: Estimasi Stock Days (konvensional vs peramalan demand).
Menampilkan hasil yang sudah dihitung pada penelitian (data dummy, titik informasi 31 Agustus 2026)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Estimasi Stock Days", page_icon="📦", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
div[data-testid="stMetric"] {background:#F2F7F7; border-radius:10px; padding:12px 16px;}
.small {color:#5b6770; font-size:0.9rem;}
</style>
""",
    unsafe_allow_html=True,
)

METODE = {"mtd": "MTD Agustus (konvensional)", "baseline": "Baseline", "sarima": "SARIMA"}
WARNA = {"mtd": "#E0A526", "baseline": "#7C8DB5", "sarima": "#1B7F79"}
BINS = [-np.inf, 13, 26, 39, np.inf]
LABEL = ["1–13 hari op.", "14–26 hari op.", "27–39 hari op.", "> 39 hari op."]


@st.cache_data
def load():
    combos = pd.read_csv(DATA / "combos.csv")
    fc = pd.read_csv(DATA / "forecast_daily.csv", parse_dates=["tanggal"])
    hist = pd.read_csv(DATA / "history_daily.csv.gz", parse_dates=["tanggal"])
    meta = json.load(open(DATA / "meta.json"))
    return combos, fc, hist, meta


combos, fc, hist, meta = load()


def kategori(x):
    return pd.cut(x, BINS, labels=LABEL)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Filter tampilan")
    himp = st.radio(
        "Himpunan kombinasi",
        ["B: seluruh kombinasi bersetok", "A*: valid pada empat metode utama"],
        help="B = 325 kombinasi bersetok. A* = 248 kombinasi yang estimasinya terdefinisi pada MTD, Baseline, SARIMA, dan ARIMA.",
    )
    area = st.multiselect("Area", sorted(combos.area.unique()))
    cab_opts = sorted(combos[combos.area.isin(area)].cabang.unique()) if area else sorted(combos.cabang.unique())
    cabang = st.multiselect("Cabang", cab_opts)
    series = st.multiselect("Series", sorted(combos.series.unique()))
    c = st.slider("Batas pemotongan Stock Days (c, hari operasional)", 30, 120, 60, step=15,
                  help="Seperti di skripsi: estimasi di atas c dipotong ke c. Nilai utama = 60.")
    tak = st.checkbox("Estimasi tak terdefinisi dianggap = c", value=True,
                      help="Estimasi tak terdefinisi bila ADS = 0 (tidak ada penjualan). Di skripsi diperlakukan sebagai c.")
    st.caption("Data dummy. Titik informasi: 31 Agustus 2026.")


def filtered():
    d = combos.copy()
    if himp.startswith("A*"):
        d = d[d.himpunan_A]
    if area:
        d = d[d.area.isin(area)]
    if cabang:
        d = d[d.cabang.isin(cabang)]
    if series:
        d = d[d.series.isin(series)]
    return d


def apply_cap(d):
    d = d.copy()
    for k in METODE:
        v = d[f"sd_{k}"]
        if tak:
            v = v.fillna(c)
        d[f"sd_{k}"] = v.clip(upper=c)
    return d


# ---------------------------------------------------------------- header
st.title("📦 Estimasi Stock Days: konvensional vs peramalan demand")
st.markdown(
    "Prototipe deployment skripsi *Perbandingan Metode Konvensional dan Metode Peramalan Demand dalam Estimasi "
    "Stock Days pada Perusahaan Retail Sepeda Motor*. Aplikasi menampilkan estimasi Stock Days per cabang × series "
    "dari tiga metode pada titik informasi **31 Agustus 2026**."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Ringkasan", "Stock Days per kombinasi", "Detail kombinasi", "Evaluasi peramalan", "Hasil terhadap acuan"]
)

# ---------------------------------------------------------------- tab 1
with tab1:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Unit stok (31 Agu 2026)", f"{meta['n_unit_stok']:,}".replace(",", "."))
    k2.metric("Kombinasi bersetok (B)", meta["n_kombinasi_bersetok"])
    k3.metric("Himpunan A*", meta["n_himpunan_A"])
    k4.metric("Cabang bersetok", combos.cabang.nunique())

    st.subheader("Tiga cara menghitung")
    st.markdown(
        f"""
Ketiganya memakai **stok 31 Agustus** dan rumus yang sama, **Stock Days = stok ÷ ADS**. Yang berbeda hanya sumber ADS
(*average daily sales*, penjualan rata-rata per hari operasional):

| Metode | Sumber ADS | Pembagi |
|---|---|---|
| **MTD Agustus** (praktik perusahaan) | Penjualan 1–31 Agustus | {meta['hari_operasional_agustus']} hari operasional |
| **Baseline** | Ramalan 1–7 September = rata-rata penjualan hari yang sama pada 4 minggu terakhir | {meta['hari_operasional_1_7_sep']} hari operasional |
| **SARIMA(1,1,1)(1,0,1,7)** | Ramalan 1–7 September dari model deret waktu musiman mingguan | {meta['hari_operasional_1_7_sep']} hari operasional |
"""
    )
    st.markdown(
        "**Cara membaca:** angka Stock Days adalah perkiraan berapa **hari operasional** stok akan bertahan bila laju "
        "penjualan mengikuti ADS tersebut. Estimasi tak terdefinisi bila ADS = 0."
    )
    st.info(
        "Hasil penelitian: SARIMA paling dekat dengan acuan realisasi, tetapi selisihnya kecil dan belum signifikan "
        "secara statistik. Aplikasi ini cocok sebagai penyaring kasar untuk meninjau stok, bukan sebagai rekomendasi operasional.",
        icon="ℹ️",
    )

# ---------------------------------------------------------------- tab 2
with tab2:
    d = apply_cap(filtered())
    st.markdown(f"**{len(d)} kombinasi** ditampilkan (batas c = {c}).")
    for k in METODE:
        d[f"kat_{k}"] = kategori(d[f"sd_{k}"])
    show = d[
        ["cabang", "area", "series", "stok", "pola_permintaan", "sd_mtd", "sd_baseline", "sd_sarima", "kat_sarima"]
    ].rename(
        columns={
            "cabang": "Cabang", "area": "Area", "series": "Series", "stok": "Stok (unit)", "pola_permintaan": "Pola permintaan",
            "sd_mtd": "MTD Agustus", "sd_baseline": "Baseline", "sd_sarima": "SARIMA", "kat_sarima": "Kategori (SARIMA)",
        }
    )
    st.dataframe(
        show.sort_values(["Stok (unit)", "SARIMA"], ascending=[False, False]),
        width="stretch",
        hide_index=True,
        height=520,
        column_config={
            "MTD Agustus": st.column_config.NumberColumn(format="%.1f"),
            "Baseline": st.column_config.NumberColumn(format="%.1f"),
            "SARIMA": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.download_button("Unduh tabel (CSV)", show.to_csv(index=False).encode("utf-8"), "stock_days_per_kombinasi.csv", "text/csv")
    st.caption(
        "Satuan: hari operasional (Minggu dan libur nasional tidak dihitung). Kategori mengikuti batas 13/26/39 hari operasional "
        "(setara 15/30/45 hari kalender)."
    )

    st.subheader("Sebaran kategori")
    cnt = pd.DataFrame({METODE[k]: d[f"kat_{k}"].value_counts().reindex(LABEL) for k in METODE})
    fig = go.Figure()
    for k in METODE:
        fig.add_bar(x=LABEL, y=cnt[METODE[k]], name=METODE[k], marker_color=WARNA[k])
    fig.update_layout(barmode="group", height=340, margin=dict(t=20, b=20), yaxis_title="Jumlah kombinasi",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- tab 3
with tab3:
    base = filtered()
    base = base[base.ada_riwayat]
    if base.empty:
        st.warning("Tidak ada kombinasi dengan riwayat penjualan pada filter ini.")
    else:
        col1, col2 = st.columns(2)
        cab = col1.selectbox("Cabang", sorted(base.cabang.unique()))
        ser = col2.selectbox("Series", sorted(base[base.cabang == cab].series.unique()))
        row = apply_cap(base[(base.cabang == cab) & (base.series == ser)]).iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Stok (unit)", int(row.stok))
        m2.metric("Stock Days MTD", f"{row.sd_mtd:.1f}")
        m3.metric("Stock Days Baseline", f"{row.sd_baseline:.1f}")
        m4.metric("Stock Days SARIMA", f"{row.sd_sarima:.1f}")

        st.subheader("Perbandingan Stock Days tiga metode")
        nama = ["Konvensional (MTD Agustus)", "Baseline", "SARIMA"]
        sd = [row.sd_mtd, row.sd_baseline, row.sd_sarima]
        figb = go.Figure(go.Bar(x=nama, y=sd, marker_color=[WARNA[k] for k in METODE],
                                text=[f"{v:.1f}" for v in sd], textposition="outside"))
        figb.update_layout(height=320, margin=dict(t=30, b=20), yaxis_title="Stock Days (hari operasional)",
                           yaxis_range=[0, max(sd) * 1.2 + 1])
        st.plotly_chart(figb, width="stretch")
        selisih = max(sd) - min(sd)
        if selisih <= 5:
            baca = "Ketiga cara hitung relatif sepakat."
        elif selisih >= 15:
            baca = "Selisih antarmetode besar, kombinasi ini layak dicek manual."
        else:
            baca = "Selisih antarmetode sedang."
        st.caption(
            f"Selisih terbesar antarmetode: {selisih:.1f} hari operasional. {baca} "
            f"Batas 5 dan 15 hari hanya acuan tampilan, bukan kriteria penelitian. Nilai di atas batas c = {c} dipotong ke c. "
            "Pembanding kasar untuk tinjauan stok, bukan rekomendasi operasional."
        )

        h = hist[(hist.cabang == cab) & (hist.series == ser)].tail(60)
        f = fc[(fc.cabang == cab) & (fc.series == ser)]
        fig = go.Figure()
        fig.add_bar(x=h.tanggal, y=h.penjualan, name="Penjualan harian (60 hari terakhir)", marker_color="#C9D3DB")
        fig.add_scatter(x=f.tanggal, y=f.baseline, name="Ramalan Baseline", mode="lines+markers", line=dict(color=WARNA["baseline"]))
        fig.add_scatter(x=f.tanggal, y=f.sarima, name="Ramalan SARIMA", mode="lines+markers", line=dict(color=WARNA["sarima"]))
        fig.add_scatter(x=f.tanggal, y=f.aktual, name="Aktual 1–7 Sep", mode="markers",
                        marker=dict(color="#C0392B", size=10, symbol="diamond"))
        fig.update_layout(height=400, margin=dict(t=20, b=20), yaxis_title="Unit per hari", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Ramalan harian 1–7 September 2026**")
        t = f[["tanggal", "operasional", "baseline", "sarima", "aktual"]].copy()
        HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]; BLN = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
        t["tanggal"] = t.tanggal.map(lambda d: f"{HARI[d.dayofweek]}, {d.day} {BLN[d.month]} {d.year}")
        t.columns = ["Tanggal", "Hari operasional", "Baseline", "SARIMA", "Aktual (unit)"]
        st.dataframe(t.round(2), hide_index=True, width="stretch")
        st.caption("Minggu 6 September adalah hari nonoperasional, sehingga ramalan semua metode = 0. Ramalan negatif dipotong ke 0.")

# ---------------------------------------------------------------- tab 4
with tab4:
    total_akt = f"{meta['total_aktual_1_7_sep']:,}".replace(",", ".")
    st.markdown(
        "Akurasi ramalan **total mingguan 1–7 September 2026** pada seluruh kombinasi bermodel "
        f"({meta['n_kombinasi_model']} kombinasi), dibandingkan dengan penjualan aktual ({total_akt} unit)."
    )
    g = fc.groupby(["cabang", "series"]).agg(baseline=("baseline", "sum"), sarima=("sarima", "sum"), arima=("arima", "sum"), aktual=("aktual", "sum"))
    rows = []
    for k, nm in [("baseline", "Baseline"), ("sarima", "SARIMA(1,1,1)(1,0,1,7)"), ("arima", "ARIMA(1,1,1), eksploratif")]:
        e = g[k] - g.aktual
        rows.append({"Model": nm, "Total prediksi": g[k].sum(), "MAE": e.abs().mean(), "RMSE": np.sqrt((e**2).mean()),
                     "WAPE (%)": e.abs().sum() / g.aktual.sum() * 100, "Bias total (%)": (g[k].sum() - g.aktual.sum()) / g.aktual.sum() * 100})
    ev = pd.DataFrame(rows).set_index("Model")
    st.dataframe(ev, width="stretch", column_config={c_: st.column_config.NumberColumn(format="%.2f") for c_ in ["Total prediksi","WAPE (%)","Bias total (%)"]} | {c_: st.column_config.NumberColumn(format="%.4f") for c_ in ["MAE","RMSE"]})
    fig = go.Figure(go.Bar(x=ev.index, y=ev["WAPE (%)"], marker_color=["#7C8DB5", "#1B7F79", "#A8C5C2"],
                           text=ev["WAPE (%)"].round(2), textposition="outside"))
    fig.update_layout(height=320, margin=dict(t=20, b=20), yaxis_title="WAPE (%)")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "SARIMA lebih akurat daripada Baseline, tetapi ARIMA tanpa musiman setara. Komponen musiman belum terbukti memberi keunggulan; "
        "SARIMA dipertahankan sebagai metode utama karena spesifikasinya ditetapkan sebelum evaluasi. Angka cocok dengan Tabel 4.10 laporan."
    )

# ---------------------------------------------------------------- tab 5
with tab5:
    st.markdown(
        "Ringkasan hasil evaluasi Stock Days terhadap **acuan realisasi R2** (stok 31 Agustus ÷ ADS aktual 1–30 September). "
        "Angka **dikutip dari laporan skripsi (Bab IV)** dan tidak dihitung ulang oleh aplikasi."
    )
    st.subheader("Kedekatan terhadap R2: MAE (hari operasional)")
    t412 = pd.DataFrame(
        {"A* (248 kombinasi)": [9.09, 8.94, 8.30, 8.45, 8.63], "B (325 kombinasi)": [8.87, 8.79, 8.36, 8.40, 9.29]},
        index=["MTD Agustus", "Baseline", "SARIMA", "ARIMA (eksploratif)", "Croston-SBA (eksploratif)"],
    )
    st.dataframe(t412.map(lambda x: f"{x:.2f}".replace(".", ",")), width="stretch")
    st.subheader("Apakah selisihnya nyata? (bootstrap berpasangan per cabang, koreksi Holm)")
    t414 = pd.DataFrame(
        [
            ["SARIMA − MTD", "−0,79 [−1,78; 0,24]", 0.38, "−0,51 [−1,39; 0,41]", 0.84],
            ["Baseline − MTD", "−0,16 [−0,54; 0,21]", 0.51, "−0,08 [−0,39; 0,22]", 0.84],
            ["SARIMA − Baseline", "−0,64 [−1,75; 0,56]", 0.51, "−0,43 [−1,37; 0,60]", 0.84],
        ],
        columns=["Perbandingan", "A*: selisih MAE [CI 95%]", "A*: p Holm", "B: selisih MAE [CI 95%]", "B: p Holm"],
    )
    for col in ["A*: p Holm", "B: p Holm"]:
        t414[col] = t414[col].map(lambda x: f"{x:.2f}".replace(".", ","))
    st.dataframe(t414, hide_index=True, width="stretch")
    st.subheader("Sensitivitas terhadap batas c (R2)")
    t416 = pd.DataFrame(
        {"Terendah pada A*": ["SARIMA"] * 4, "Terendah pada B": ["SARIMA", "SARIMA", "SARIMA", "MTD Agustus"]},
        index=["c = 30", "c = 60 (utama)", "c = 90", "c = 120"],
    )
    st.dataframe(t416, width="stretch")
    st.subheader("Akurasi kategori aging terhadap R2")
    st.dataframe(pd.DataFrame({"Akurasi kategori (%)": ["62,5", "64,3", "66,5"]}, index=["MTD Agustus", "Baseline", "SARIMA"]), width="stretch")
    st.warning(
        "Semua interval kepercayaan memuat nol, jadi belum ditemukan perbedaan yang signifikan. SARIMA unggul secara numerik, "
        "tetapi belum terbukti lebih baik daripada MTD Agustus. Hasil bergantung pada batas c dan pada satu titik keputusan (31 Agustus 2026).",
        icon="⚠️",
    )

st.divider()
st.caption("Prototipe penelitian untuk tujuan akademik. Data dummy. Bukan rekomendasi operasional.")
