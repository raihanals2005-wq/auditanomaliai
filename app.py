import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="AI Deteksi Anomali Transaksi", layout="wide")
st.title("AI Deteksi Anomali Transaksi")
st.caption("Teknologi Audit: memeriksa 100% transaksi dengan Isolation Forest, Benford's Law, dan aturan audit")

KOLOM = ["tanggal", "uraian", "akun", "pihak", "jumlah"]

file = st.sidebar.file_uploader("Upload data transaksi (CSV)", type="csv")
TEMPLATE = (
    "tanggal,uraian,akun,pihak,jumlah\n"
    "2026-03-02,Pembelian ATK,Belanja ATK,CV Maju Jaya,2500000\n"
    "2026-03-05,Perjalanan dinas,Belanja Perjalanan Dinas,PT Bina Karya,4200000\n"
    "2026-03-09,Jasa pemeliharaan,Belanja Pemeliharaan,UD Sumber Rejeki,3100000\n"
)
st.sidebar.download_button("Unduh template CSV", TEMPLATE.encode("utf-8"),
                           "template_transaksi.csv", "text/csv")
kontaminasi = st.sidebar.slider("Perkiraan proporsi anomali", 0.01, 0.20, 0.05, 0.01)

if file is None:
    st.info("Belum ada file diupload, jadi yang tampil adalah data contoh. "
            "Format CSV: " + ", ".join(KOLOM))
    df = pd.read_csv("data_contoh.csv")
else:
    df = pd.read_csv(file)

kurang = [k for k in KOLOM if k not in df.columns]
if kurang:
    st.error("Kolom belum lengkap. Yang kurang: " + ", ".join(kurang))
    st.stop()

df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
df["jumlah"] = pd.to_numeric(df["jumlah"], errors="coerce")
df = df.dropna(subset=["tanggal", "jumlah"]).reset_index(drop=True)

# 1. Model AI: Isolation Forest
fitur = pd.DataFrame({
    "log_jumlah": np.log1p(df["jumlah"].abs()),
    "hari": df["tanggal"].dt.dayofweek,
})
model = IsolationForest(contamination=kontaminasi, random_state=42)
df["flag_ai"] = model.fit_predict(fitur) == -1
df["skor_ai"] = (-model.score_samples(fitur)).round(3)

# 2. Aturan audit
df["flag_ganda"] = df.duplicated(subset=["tanggal", "pihak", "jumlah"], keep=False)
df["flag_bulat"] = (df["jumlah"] >= 10_000_000) & (df["jumlah"] % 1_000_000 == 0)
df["flag_akhir_pekan"] = df["tanggal"].dt.dayofweek >= 5

def alasan(r):
    a = []
    if r["flag_ai"]:
        a.append("Menyimpang menurut AI")
    if r["flag_ganda"]:
        a.append("Transaksi ganda")
    if r["flag_bulat"]:
        a.append("Nominal bulat besar")
    if r["flag_akhir_pekan"]:
        a.append("Transaksi akhir pekan")
    return "; ".join(a)

df["alasan"] = df.apply(alasan, axis=1)
df["jumlah_flag"] = df[["flag_ai", "flag_ganda", "flag_bulat", "flag_akhir_pekan"]].sum(axis=1)

# Skor risiko 0-100: 50% dari skor AI (dinormalkan) + bobot aturan audit
ai_norm = (df["skor_ai"] - df["skor_ai"].min()) / (df["skor_ai"].max() - df["skor_ai"].min() + 1e-9)
df["skor_risiko"] = (50 * ai_norm + 20 * df["flag_ganda"] + 15 * df["flag_bulat"]
                     + 15 * df["flag_akhir_pekan"] + 15 * df["flag_ai"]).clip(upper=100).round().astype(int)
df["level_risiko"] = pd.cut(df["skor_risiko"], [-1, 39, 69, 100], labels=["Rendah", "Sedang", "Tinggi"]).astype(str)
temuan = df[df["jumlah_flag"] > 0].sort_values("skor_risiko", ascending=False)
df["status"] = np.where(df["jumlah_flag"] > 0, "Ditandai", "Normal")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total transaksi diperiksa", f"{len(df):,}")
c2.metric("Transaksi ditandai", f"{len(temuan):,}")
c3.metric("Persentase ditandai", f"{len(temuan) / len(df):.1%}")
c4.metric("Risiko tinggi", f"{(temuan['level_risiko'] == 'Tinggi').sum():,}")

st.subheader("Sebaran transaksi")
grafik = alt.Chart(df).mark_circle(size=60).encode(
    x="tanggal:T",
    y=alt.Y("jumlah:Q", title="Jumlah (Rp)"),
    color=alt.Color("status:N", scale=alt.Scale(domain=["Normal", "Ditandai"],
                                                range=["#4c78a8", "#e45756"])),
    tooltip=["tanggal", "uraian", "pihak", "jumlah", "skor_risiko", "alasan"],
).interactive()
st.altair_chart(grafik, width="stretch")

st.subheader("Daftar transaksi yang perlu diperiksa auditor")
st.caption("Urut dari skor risiko tertinggi (0-100). Level: Rendah < 40, Sedang 40-69, Tinggi >= 70.")
st.dataframe(temuan[KOLOM + ["skor_risiko", "level_risiko", "alasan"]], width="stretch")
st.download_button("Unduh temuan (CSV)", temuan[KOLOM + ["skor_risiko", "level_risiko", "alasan"]]
                   .to_csv(index=False).encode("utf-8"), "temuan_audit.csv", "text/csv")

# Peringkat pihak berisiko
st.subheader("Peringkat pihak berisiko")
per_pihak = df.groupby("pihak").agg(
    jumlah_transaksi=("jumlah", "size"),
    ditandai=("jumlah_flag", lambda x: int((x > 0).sum())),
    rata_rata_skor=("skor_risiko", "mean"),
).reset_index()
per_pihak["persen_ditandai"] = (per_pihak["ditandai"] / per_pihak["jumlah_transaksi"] * 100).round(1)
per_pihak["rata_rata_skor"] = per_pihak["rata_rata_skor"].round(1)
per_pihak = per_pihak.sort_values(["ditandai", "rata_rata_skor"], ascending=False).reset_index(drop=True)
st.dataframe(per_pihak, width="stretch")
st.bar_chart(per_pihak.set_index("pihak")["ditandai"])

# 3. Benford's Law
st.subheader("Analisis Benford's Law (digit pertama)")
d = df.loc[df["jumlah"] >= 1, "jumlah"].astype(int).astype(str).str[0].astype(int)
obs = d.value_counts(normalize=True).reindex(range(1, 10), fill_value=0)
exp = pd.Series(np.log10(1 + 1 / np.arange(1, 10)), index=range(1, 10))
st.bar_chart(pd.DataFrame({"Aktual": obs, "Benford": exp}))
mad = (obs - exp).abs().mean()
if mad < 0.006:
    hasil = "sangat sesuai"
elif mad < 0.012:
    hasil = "cukup sesuai"
elif mad < 0.015:
    hasil = "sedikit menyimpang"
else:
    hasil = "tidak sesuai, perlu ditelusuri"
st.write(f"MAD = **{mad:.4f}**. Distribusi digit pertama data ini **{hasil}** dengan Benford's Law.")
st.caption("Hasil ini hanya indikator awal. Auditor tetap perlu memeriksa bukti pendukung transaksi.")
