"""
BocorRadar AI - Deteksi Pemborosan & Kebocoran Anggaran
Stack: Python + Streamlit + Groq (LLM) | Deploy: GitHub -> Streamlit Community Cloud

Cara kerja (Sensing -> Thinking -> Acting):
  1. Sensing : baca data transaksi (+ anggaran + benchmark) dari Excel
  2. Thinking: 8 aturan deteksi (Python) memberi skor risiko tiap transaksi
  3. Acting  : LLM (Groq) menulis komentar eksekutif & rekomendasi tindak lanjut
"""

# =====================================================================
# BAGIAN 1 - LOGIKA DETEKSI (murni pandas/numpy, tanpa Streamlit)
# =====================================================================
import io
import os

import numpy as np
import pandas as pd

REQUIRED = ["tanggal", "no_transaksi", "departemen", "kategori", "vendor", "jumlah"]
OPTIONAL = ["deskripsi", "pemohon", "approver", "metode_bayar"]

ALIASES = {
    "date": "tanggal", "tgl": "tanggal", "tanggal_transaksi": "tanggal",
    "nomor_transaksi": "no_transaksi", "no_trx": "no_transaksi", "id_transaksi": "no_transaksi",
    "department": "departemen", "dept": "departemen", "divisi": "departemen",
    "category": "kategori", "akun": "kategori", "nama_akun": "kategori",
    "supplier": "vendor", "pemasok": "vendor", "penerima": "vendor",
    "amount": "jumlah", "nilai": "jumlah", "nominal": "jumlah", "realisasi": "jumlah",
    "description": "deskripsi", "keterangan": "deskripsi",
    "requester": "pemohon", "pembuat": "pemohon", "diajukan_oleh": "pemohon",
    "approved_by": "approver", "disetujui_oleh": "approver", "penyetuju": "approver",
    "payment_method": "metode_bayar", "metode_pembayaran": "metode_bayar",
    "budget": "anggaran", "plan": "anggaran", "month": "bulan", "periode": "bulan",
    "batas": "batas_wajar", "benchmark": "batas_wajar",
}

LABELS = {
    "duplikat": "Kemungkinan pembayaran ganda",
    "outlier": "Nilai jauh di atas kewajaran kategori",
    "bawah_batas": "Tepat di bawah batas persetujuan",
    "pecah_transaksi": "Indikasi transaksi dipecah",
    "di_atas_benchmark": "Melebihi batas wajar benchmark",
    "approval_sendiri": "Pemohon = penyetuju",
    "akhir_pekan": "Transaksi di akhir pekan",
    "angka_bulat": "Nominal bulat besar",
}

WEIGHTS = {
    "duplikat": 40, "outlier": 25, "bawah_batas": 20, "pecah_transaksi": 25,
    "di_atas_benchmark": 20, "approval_sendiri": 30, "akhir_pekan": 5, "angka_bulat": 5,
}

DEFAULT_PARAMS = {
    "threshold": 50_000_000,   # batas persetujuan berjenjang (Rp)
    "margin": 0.10,            # 10% di bawah batas dianggap "mepet"
    "dup_days": 3,             # jendela waktu duplikat (hari)
    "z_cut": 3.5,              # ambang robust z-score
    "tolerance": 10.0,         # toleransi overspend (%)
}


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = []
    for c in df.columns:
        c = str(c).strip().lower().replace(" ", "_").replace(".", "")
        cols.append(ALIASES.get(c, c))
    df.columns = cols
    return df


def prepare_transactions(raw: pd.DataFrame):
    df = normalize_cols(raw)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Kolom yang terbaca: " + ", ".join(map(str, df.columns))
        )
    n_before = len(df)
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
    df["jumlah"] = pd.to_numeric(df["jumlah"], errors="coerce")
    df = df.dropna(subset=["tanggal", "jumlah"])
    df = df[df["jumlah"] > 0].reset_index(drop=True)
    dropped = n_before - len(df)
    for c in ["departemen", "kategori", "vendor", "no_transaksi"]:
        df[c] = df[c].astype(str).str.strip()
    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str).str.strip()
    df["bulan"] = df["tanggal"].dt.strftime("%Y-%m")
    return df, dropped


def prepare_budget(raw: pd.DataFrame) -> pd.DataFrame:
    b = normalize_cols(raw)
    need = ["departemen", "kategori", "bulan", "anggaran"]
    missing = [c for c in need if c not in b.columns]
    if missing:
        raise ValueError("Sheet Anggaran kekurangan kolom: " + ", ".join(missing))
    b["bulan"] = pd.to_datetime(b["bulan"], errors="coerce").dt.strftime("%Y-%m")
    b["anggaran"] = pd.to_numeric(b["anggaran"], errors="coerce")
    b = b.dropna(subset=["bulan", "anggaran"])
    for c in ["departemen", "kategori"]:
        b[c] = b[c].astype(str).str.strip()
    return b.groupby(["bulan", "departemen", "kategori"], as_index=False)["anggaran"].sum()


def prepare_benchmark(raw: pd.DataFrame) -> dict:
    bm = normalize_cols(raw)
    if "kategori" not in bm.columns or "batas_wajar" not in bm.columns:
        raise ValueError("Sheet Benchmark butuh kolom: kategori, batas_wajar")
    bm["batas_wajar"] = pd.to_numeric(bm["batas_wajar"], errors="coerce")
    bm = bm.dropna(subset=["batas_wajar"])
    bm["kategori"] = bm["kategori"].astype(str).str.strip()
    return dict(zip(bm["kategori"], bm["batas_wajar"]))


def _robust_z(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0:
        sd = s.std(ddof=0)
        return (s - med) / sd if sd > 0 else s * 0.0
    return 0.6745 * (s - med) / mad


def detect_anomalies(df: pd.DataFrame, p: dict, benchmark: dict | None = None) -> pd.DataFrame:
    df = df.copy()
    t = p["threshold"]
    flags = {}

    # 1. Duplikat: vendor + nominal sama dalam jendela N hari
    d = df.sort_values("tanggal")
    gap = d.groupby(["vendor", "jumlah"])["tanggal"].diff().dt.days
    flags["duplikat"] = df.index.isin(gap[gap <= p["dup_days"]].index)

    # 2. Outlier per kategori (robust z-score, hanya sisi atas)
    z = df.groupby("kategori")["jumlah"].transform(_robust_z)
    cnt_k = df.groupby("kategori")["jumlah"].transform("count")
    flags["outlier"] = ((z > p["z_cut"]) & (cnt_k >= 5)).to_numpy()
    df["z_score"] = z.round(2)

    # 3. Tepat di bawah batas persetujuan
    flags["bawah_batas"] = ((df["jumlah"] >= t * (1 - p["margin"])) & (df["jumlah"] < t)).to_numpy()

    # 4. Pemecahan transaksi: vendor+dept+tanggal sama, tiap item < batas, total >= batas
    g = df.groupby(["vendor", "departemen", df["tanggal"].dt.date])["jumlah"]
    flags["pecah_transaksi"] = (
        (g.transform("count") >= 2) & (g.transform("sum") >= t) & (g.transform("max") < t)
    ).to_numpy()
    # transaksi yang dipecah tidak dihitung lagi sebagai duplikat (hindari hitung ganda)
    flags["duplikat"] = flags["duplikat"] & ~flags["pecah_transaksi"]

    # 5. Melebihi benchmark kategori (opsional)
    if benchmark:
        batas = df["kategori"].map(benchmark)
        flags["di_atas_benchmark"] = (df["jumlah"] > batas).fillna(False).to_numpy()
    else:
        batas = pd.Series(np.nan, index=df.index)
        flags["di_atas_benchmark"] = np.zeros(len(df), dtype=bool)

    # 6. Pemohon = penyetuju (opsional)
    pem, apr = df["pemohon"].str.lower(), df["approver"].str.lower()
    flags["approval_sendiri"] = ((pem != "") & (pem == apr)).to_numpy()

    # 7. Akhir pekan  8. Nominal bulat besar
    flags["akhir_pekan"] = (df["tanggal"].dt.dayofweek >= 5).to_numpy()
    flags["angka_bulat"] = ((df["jumlah"] % 1_000_000 == 0) & (df["jumlah"] >= 5_000_000)).to_numpy()

    flag_df = pd.DataFrame(flags, index=df.index)
    df["skor_risiko"] = sum(flag_df[k].astype(int) * WEIGHTS[k] for k in flag_df.columns).clip(upper=100)
    df["indikator"] = flag_df.apply(
        lambda r: "; ".join(LABELS[k] for k in flag_df.columns if r[k]), axis=1
    )
    df["level_risiko"] = np.select(
        [df["skor_risiko"] >= 60, df["skor_risiko"] >= 30, df["skor_risiko"] > 0],
        ["Tinggi", "Sedang", "Rendah"], default="Normal",
    )

    # Estimasi potensi pemborosan (konservatif, bukan vonis)
    med = df.groupby("kategori")["jumlah"].transform("median")
    df["estimasi_potensi_pemborosan"] = np.select(
        [flag_df["duplikat"].to_numpy(), flag_df["di_atas_benchmark"].to_numpy(), flag_df["outlier"].to_numpy()],
        [df["jumlah"], df["jumlah"] - batas, df["jumlah"] - med],
        default=0.0,
    )
    df["estimasi_potensi_pemborosan"] = df["estimasi_potensi_pemborosan"].clip(lower=0)
    return df, flag_df


def budget_variance(df: pd.DataFrame, bud: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    act = (df.groupby(["bulan", "departemen", "kategori"], as_index=False)["jumlah"]
             .sum().rename(columns={"jumlah": "realisasi"}))
    m = act.merge(bud, on=["bulan", "departemen", "kategori"], how="outer")
    m[["realisasi", "anggaran"]] = m[["realisasi", "anggaran"]].fillna(0)
    m["selisih"] = m["realisasi"] - m["anggaran"]
    m["selisih_pct"] = np.where(m["anggaran"] > 0, m["selisih"] / m["anggaran"] * 100, np.nan)
    m["status"] = np.select(
        [(m["anggaran"] == 0) & (m["realisasi"] > 0), m["selisih_pct"] > tolerance],
        ["Tanpa anggaran", "Overspend"], default="Wajar",
    )
    return m.sort_values("selisih", ascending=False).reset_index(drop=True)


def vendor_concentration(df: pd.DataFrame, share: float = 0.6) -> pd.DataFrame:
    tot = df.groupby("kategori")["jumlah"].sum()
    nven = df.groupby("kategori")["vendor"].nunique()
    top = (df.groupby(["kategori", "vendor"])["jumlah"].sum().reset_index()
             .sort_values("jumlah", ascending=False).drop_duplicates("kategori"))
    top["porsi_pct"] = top["jumlah"] / top["kategori"].map(tot) * 100
    top["jumlah_vendor"] = top["kategori"].map(nven)
    return top[top["porsi_pct"] >= share * 100].sort_values("porsi_pct", ascending=False).reset_index(drop=True)


def mask_vendors(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    mapping = {v: f"Vendor-{i + 1:03d}" for i, v in enumerate(sorted(df["vendor"].unique()))}
    df["vendor"] = df["vendor"].map(mapping)
    return df


def rp(x) -> str:
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def build_summary(df, var, conc) -> str:
    flagged = df[df["skor_risiko"] >= 30]
    lines = [
        f"Periode data: {df['tanggal'].min():%d-%m-%Y} s.d. {df['tanggal'].max():%d-%m-%Y}",
        f"Total transaksi: {len(df)} | Total belanja: {rp(df['jumlah'].sum())}",
        f"Transaksi risiko Sedang/Tinggi: {len(flagged)} ({len(flagged) / len(df):.1%}) senilai {rp(flagged['jumlah'].sum())}",
        f"Estimasi potensi pemborosan (konservatif): {rp(df['estimasi_potensi_pemborosan'].sum())}",
        "",
        "Jumlah transaksi per indikator:",
    ]
    for k, lab in LABELS.items():
        n = int(df["indikator"].str.contains(lab, regex=False).sum())
        if n:
            lines.append(f"- {lab}: {n}")
    top = flagged.sort_values("skor_risiko", ascending=False).head(15)
    if len(top):
        lines += ["", "15 transaksi skor tertinggi:",
                  top[["tanggal", "departemen", "kategori", "vendor", "jumlah", "skor_risiko", "indikator"]]
                  .assign(tanggal=lambda x: x["tanggal"].dt.strftime("%Y-%m-%d")).to_string(index=False)]
    if var is not None and len(var):
        over = var[var["status"] != "Wajar"].head(10)
        if len(over):
            lines += ["", "Deviasi anggaran terbesar:",
                      over[["bulan", "departemen", "kategori", "anggaran", "realisasi", "selisih_pct", "status"]]
                      .round(1).to_string(index=False)]
    if len(conc):
        lines += ["", "Konsentrasi vendor (>=60% belanja satu kategori):",
                  conc[["kategori", "vendor", "porsi_pct", "jumlah_vendor"]].round(1).to_string(index=False)]
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "Anda adalah analis FP&A dan internal audit senior di Indonesia. Tugas Anda menilai indikasi "
    "pemborosan dan kebocoran anggaran dari ringkasan hasil deteksi otomatis.\n"
    "Aturan: (1) Hanya gunakan angka yang ada di data, jangan mengarang. (2) Bedakan 'indikasi' dari "
    "'bukti'; jangan menuduh orang atau vendor melakukan fraud. (3) Tulis dalam Bahasa Indonesia, "
    "nominal dalam Rupiah.\n"
    "Format jawaban: **Ringkasan Eksekutif** (3-4 kalimat); **Temuan Utama** (urut prioritas, sebut angka); "
    "**Kemungkinan Penyebab** (hipotesis); **Rekomendasi Tindak Lanjut** (langkah konkret & perbaikan kontrol); "
    "**Dokumen/Data yang Perlu Diverifikasi**."
)


def make_template() -> bytes:
    tx = pd.DataFrame([{
        "Tanggal": "2026-01-15", "No Transaksi": "TRX-0001", "Departemen": "Operasional",
        "Kategori": "ATK", "Deskripsi": "Pembelian kertas A4", "Vendor": "PT Contoh Sejahtera",
        "Jumlah": 2_500_000, "Pemohon": "Budi", "Approver": "Sari", "Metode Bayar": "Transfer",
    }])
    bud = pd.DataFrame([{"Bulan": "2026-01", "Departemen": "Operasional", "Kategori": "ATK", "Anggaran": 6_000_000}])
    bm = pd.DataFrame([{"Kategori": "ATK", "Batas Wajar": 5_000_000}])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        tx.to_excel(w, sheet_name="Transaksi", index=False)
        bud.to_excel(w, sheet_name="Anggaran", index=False)
        bm.to_excel(w, sheet_name="Benchmark", index=False)
    return buf.getvalue()


# =====================================================================
# BAGIAN 2 - ANTARMUKA STREAMLIT
# =====================================================================
import matplotlib.pyplot as plt
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="BocorRadar AI", page_icon="📡", layout="wide")


def get_api_key():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def show_df(d: pd.DataFrame, money=(), pct=()):
    fmt = {c: "{:,.0f}" for c in money if c in d.columns}
    fmt.update({c: "{:,.1f}%" for c in pct if c in d.columns})
    st.dataframe(d.style.format(fmt, na_rep="-"))


def ask_groq(model: str, user_msg: str) -> str:
    client = Groq(api_key=get_api_key())
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        temperature=0.2,
        max_tokens=1800,
    )
    return r.choices[0].message.content


st.title("📡 BocorRadar AI")
st.caption("Deteksi pemborosan & kebocoran anggaran - unggah data transaksi, dapatkan temuan dan rekomendasi.")

# ---- Sidebar ----
with st.sidebar:
    st.header("⚙️ Pengaturan")
    model = st.selectbox(
        "Model LLM (Groq)",
        ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"],
    )
    st.subheader("Parameter deteksi")
    threshold = st.number_input("Batas persetujuan (Rp)", min_value=0, value=DEFAULT_PARAMS["threshold"], step=5_000_000)
    margin = st.slider("Zona 'mepet' di bawah batas (%)", 1, 30, 10) / 100
    dup_days = st.slider("Jendela duplikat (hari)", 0, 14, DEFAULT_PARAMS["dup_days"])
    z_cut = st.slider("Sensitivitas outlier (z-score)", 2.0, 6.0, DEFAULT_PARAMS["z_cut"], 0.5)
    tolerance = st.slider("Toleransi overspend (%)", 0, 50, 10)
    st.subheader("Privasi")
    mask = st.checkbox("Samarkan nama vendor sebelum dikirim ke AI", value=True)
    st.download_button("📥 Unduh template data", make_template(), "Template_BocorRadar.xlsx")

params = {"threshold": threshold, "margin": margin, "dup_days": dup_days, "z_cut": z_cut, "tolerance": tolerance}

up = st.file_uploader("📂 Unggah data (Excel .xlsx: sheet Transaksi, opsional Anggaran & Benchmark)", type=["xlsx"])
if up is None:
    st.info("Unggah file Excel untuk memulai. Belum punya data? Unduh template di sidebar.")
    st.stop()

try:
    xls = pd.ExcelFile(up)
    names = {s.strip().lower(): s for s in xls.sheet_names}
    tx_sheet = names.get("transaksi", xls.sheet_names[0])
    df_raw = xls.parse(tx_sheet)
    df, dropped = prepare_transactions(df_raw)
    bud = prepare_budget(xls.parse(names["anggaran"])) if "anggaran" in names else None
    bench = prepare_benchmark(xls.parse(names["benchmark"])) if "benchmark" in names else None
except Exception as e:
    st.error(f"Gagal membaca file: {e}")
    st.stop()

if df.empty:
    st.error("Tidak ada baris transaksi valid.")
    st.stop()
if dropped:
    st.warning(f"{dropped} baris diabaikan (tanggal/jumlah tidak valid atau ≤ 0).")

res, flag_df = detect_anomalies(df, params, bench)
var = budget_variance(res, bud, tolerance) if bud is not None else None
conc = vendor_concentration(res)

flagged = res[res["skor_risiko"] >= 30]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total belanja", rp(res["jumlah"].sum()))
c2.metric("Transaksi berisiko (Sedang/Tinggi)", f"{len(flagged)}", f"{len(flagged) / len(res):.1%} dari total", delta_color="off")
c3.metric("Nilai transaksi berisiko", rp(flagged["jumlah"].sum()))
c4.metric("Estimasi potensi pemborosan", rp(res["estimasi_potensi_pemborosan"].sum()))

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Ringkasan", "🚩 Transaksi Mencurigakan", "💰 Anggaran vs Realisasi", "🏢 Vendor", "🤖 Komentar AI"]
)

with tab1:
    colA, colB = st.columns(2)
    with colA:
        st.subheader("Temuan per indikator")
        counts = {LABELS[k]: int(flag_df[k].sum()) for k in flag_df.columns if flag_df[k].sum() > 0}
        if counts:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.barh(list(counts.keys()), list(counts.values()), color="#d9534f")
            ax.invert_yaxis()
            ax.set_xlabel("Jumlah transaksi")
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.success("Tidak ada indikator yang terpicu.")
    with colB:
        st.subheader("Potensi pemborosan per departemen")
        pw = res.groupby("departemen")["estimasi_potensi_pemborosan"].sum().sort_values()
        if pw.sum() > 0:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.barh(pw.index, pw.values / 1e6, color="#f0ad4e")
            ax.set_xlabel("Rp juta")
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.write("Tidak ada estimasi potensi pemborosan.")
    st.subheader("Distribusi level risiko")
    st.bar_chart(res["level_risiko"].value_counts().reindex(["Tinggi", "Sedang", "Rendah", "Normal"]).fillna(0))

with tab2:
    lvl = st.multiselect("Filter level risiko", ["Tinggi", "Sedang", "Rendah"], default=["Tinggi", "Sedang"])
    view = res[res["level_risiko"].isin(lvl)].sort_values("skor_risiko", ascending=False)
    cols = ["tanggal", "no_transaksi", "departemen", "kategori", "vendor", "jumlah",
            "skor_risiko", "level_risiko", "indikator", "estimasi_potensi_pemborosan"]
    show_df(view[cols].assign(tanggal=view["tanggal"].dt.strftime("%Y-%m-%d")),
            money=["jumlah", "estimasi_potensi_pemborosan"])
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        view[cols].to_excel(w, sheet_name="Temuan", index=False)
        if var is not None:
            var.to_excel(w, sheet_name="Anggaran_vs_Realisasi", index=False)
        conc.to_excel(w, sheet_name="Konsentrasi_Vendor", index=False)
    st.download_button("📥 Unduh hasil (Excel)", out.getvalue(), "Hasil_BocorRadar.xlsx")

with tab3:
    if var is None:
        st.info("Tambahkan sheet 'Anggaran' (Bulan, Departemen, Kategori, Anggaran) untuk analisis ini.")
    else:
        by_dept = var.groupby("departemen")[["anggaran", "realisasi"]].sum()
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = np.arange(len(by_dept))
        ax.bar(x - 0.2, by_dept["anggaran"] / 1e6, 0.4, label="Anggaran", color="#5bc0de")
        ax.bar(x + 0.2, by_dept["realisasi"] / 1e6, 0.4, label="Realisasi", color="#d9534f")
        ax.set_xticks(x)
        ax.set_xticklabels(by_dept.index, rotation=20)
        ax.set_ylabel("Rp juta")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        st.subheader("Deviasi per bulan/departemen/kategori")
        only = st.checkbox("Hanya yang melampaui toleransi", value=True)
        v = var[var["status"] != "Wajar"] if only else var
        show_df(v, money=["anggaran", "realisasi", "selisih"], pct=["selisih_pct"])

with tab4:
    st.subheader("Konsentrasi vendor (≥ 60% belanja satu kategori)")
    if len(conc):
        show_df(conc, money=["jumlah"], pct=["porsi_pct"])
        st.caption("Konsentrasi tinggi bukan otomatis salah, tetapi layak dicek: apakah ada tender/perbandingan harga?")
    else:
        st.success("Tidak ada kategori dengan konsentrasi vendor ≥ 60%.")
    st.subheader("10 vendor dengan belanja terbesar")
    tv = res.groupby("vendor").agg(total=("jumlah", "sum"), transaksi=("jumlah", "count"),
                                   skor_rata2=("skor_risiko", "mean")).sort_values("total", ascending=False).head(10)
    show_df(tv.reset_index(), money=["total"])

with tab5:
    if not get_api_key():
        st.error("🔑 GROQ_API_KEY belum diatur. Isi di Streamlit Secrets atau file .env.")
    else:
        df_ai = mask_vendors(res) if mask else res
        conc_ai = vendor_concentration(df_ai)
        summary = build_summary(df_ai, var, conc_ai)
        with st.expander("Lihat ringkasan yang dikirim ke AI"):
            st.text(summary)
        extra = st.text_area("Pertanyaan/fokus tambahan (opsional)",
                             "Berikan komentar eksekutif dan rekomendasi tindak lanjut.")
        if st.button("🤖 Hasilkan Komentar AI"):
            with st.spinner("AI sedang menganalisis..."):
                try:
                    st.session_state["ai_out"] = ask_groq(model, f"Data hasil deteksi:\n{summary}\n\nPermintaan: {extra}")
                except Exception as e:
                    st.session_state["ai_out"] = f"Gagal memanggil Groq: {e}"
        if "ai_out" in st.session_state:
            st.markdown(st.session_state["ai_out"])
        st.caption("⚠️ Hasil adalah indikasi awal berbasis aturan statistik, bukan bukti kecurangan. Verifikasi ke dokumen sumber.")
