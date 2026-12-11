import io
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Bike Sharing Analytics", page_icon="🚲", layout="wide")

# ---------- Warm beige / grey / matcha styling ----------
MATCHA = "#78966B"
MATCHA_DARK = "#526B4B"
SAGE = "#E7EDE2"
BEIGE = "#F4F0E6"
CREAM = "#FBF9F4"
CHARCOAL = "#454A43"
MUTED = "#73786F"

# Plotly theme shared by all charts.
import plotly.io as pio
pio.templates["matcha"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=CREAM,
        plot_bgcolor=CREAM,
        font=dict(family="Arial, sans-serif", color="#000000", size=13),
        title=dict(font=dict(color="#000000", size=17)),
        colorway=[MATCHA, "#A7B89A", "#C5B99F", "#87939A", "#B5A58A", "#657D60"],
        xaxis=dict(showgrid=True, gridcolor="#E8E4DA", zerolinecolor="#D8D3C7", linecolor="#D8D3C7", tickfont=dict(color="#000000"), title_font=dict(color="#000000")),
        yaxis=dict(showgrid=True, gridcolor="#E8E4DA", zerolinecolor="#D8D3C7", linecolor="#D8D3C7", tickfont=dict(color="#000000"), title_font=dict(color="#000000")),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#000000")),
        margin=dict(l=25, r=20, t=55, b=35),
    )
)
px.defaults.template = "matcha"
pio.templates.default = "matcha"
px.defaults.color_discrete_sequence = [MATCHA, "#A7B89A", "#C5B99F", "#87939A", "#B5A58A", "#657D60"]

st.markdown("""
<style>
    :root { color-scheme: light; }
    html, body, [data-testid="stAppViewContainer"] { background: #F4F0E6 !important; color: #454A43 !important; }
    .stApp { background: #F4F0E6 !important; color: #454A43 !important; }
    [data-testid="stHeader"] { background: rgba(244,240,230,.96) !important; }
    [data-testid="stSidebar"] { background: #E7EDE2 !important; border-right: 1px solid #D6DECF; }
    [data-testid="stSidebar"] * { color: #454A43 !important; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section { background: #FBF9F4 !important; border: 1px dashed #A7B89A; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2.2rem; max-width: 1500px; }
    .hero { background: linear-gradient(115deg,#526B4B,#78966B); padding: 25px 28px;
            border-radius: 18px; color: #FBF9F4; margin-bottom: 22px; box-shadow: 0 5px 18px rgba(82,107,75,.12); }
    .hero h1 { color:#FBF9F4 !important; margin:0; font-size: 2rem; letter-spacing: -.4px; }
    .hero p { color:#F0F3EA !important; margin:8px 0 0 0; }

    /* Semua KPI: label, angka, delta dan ikon memakai matcha gelap pada kartu cream. */
    div[data-testid="stMetric"] { background:#FBF9F4 !important; border:1px solid #E5E0D5;
        padding:17px 19px; border-radius:16px; box-shadow:0 3px 12px rgba(69,74,67,.055); }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {
        color:#526B4B !important; fill:#526B4B !important; opacity:1 !important;
    }

    /* Teks dan elemen form di area konten */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stCaption, label,
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
    [data-testid="stText"], [data-testid="stText"] * { color:#454A43; }
    h1, h2, h3, h4, h5, h6 { color:#526B4B !important; }
    .section-title { color:#526B4B !important; font-size:1.18rem; font-weight:750; margin: 10px 0 13px; }
    .note { background:#E7EDE2; border-left:4px solid #78966B; padding:13px 16px;
            border-radius:9px; color:#454A43 !important; }

    /* Plotly: styling hanya pada wadah. Jangan menimpa elemen SVG internal
       karena dapat membuat layer grafik (garis, batang, sumbu) tidak ter-render. */
    div[data-testid="stPlotlyChart"] { background:#FBF9F4 !important; border:1px solid #E7E1D6; border-radius:15px; padding:8px; }

    /* Tabel data: latar cream dan tulisan matcha, bukan tabel gelap bawaan tema browser. */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background:#FBF9F4 !important; color:#526B4B !important;
        border:1px solid #E5E0D5 !important; border-radius:12px;
    }
    [data-testid="stDataFrame"] *, [data-testid="stTable"] * { color:#526B4B !important; }
    [data-testid="stDataFrame"] [role="columnheader"] { background:#E7EDE2 !important; color:#526B4B !important; }

    div[data-testid="stExpander"] { background:#FBF9F4; border:1px solid #E5E0D5; border-radius:12px; }
    div.stButton > button[kind="primary"] { background:#657D60; border:1px solid #657D60; color:white !important; border-radius:10px; }
    div.stButton > button[kind="primary"]:hover { background:#526B4B; border-color:#526B4B; color:white !important; }
    [data-testid="stAlert"] { border-radius:12px; }
</style>
""", unsafe_allow_html=True)

def show_plotly(fig, **kwargs):
    """Apply high-contrast black text to every Plotly chart before rendering."""
    fig.update_layout(
        font=dict(family="Arial, sans-serif", size=13, color="#111111"),
        title=dict(font=dict(family="Arial, sans-serif", size=17, color="#111111")),
        paper_bgcolor=CREAM,
        plot_bgcolor=CREAM,
        legend=dict(font=dict(color="#111111"), bgcolor="rgba(0,0,0,0)"),
    )
    # Explicitly style each axis; layout templates alone can be overridden by
    # Plotly Express defaults or per-chart layout settings.
    fig.for_each_xaxis(lambda axis: axis.update(
        tickfont=dict(color="#111111", size=12),
        title_font=dict(color="#111111", size=13),
        showgrid=True, gridcolor="#E8E4DA", zerolinecolor="#D8D3C7"
    ))
    fig.for_each_yaxis(lambda axis: axis.update(
        tickfont=dict(color="#111111", size=12),
        title_font=dict(color="#111111", size=13),
        showgrid=True, gridcolor="#E8E4DA", zerolinecolor="#D8D3C7"
    ))
    st.plotly_chart(fig, **kwargs)


UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

@st.cache_data(show_spinner=False)
def load_from_url():
    req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        content = response.read()
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        with zf.open("hour.csv") as f:
            return pd.read_csv(f)

def normalize_data(raw):
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"cnt", "hr", "season", "weathersit", "temp", "hum", "windspeed"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(sorted(missing)))
    if "dteday" in df.columns:
        df["dteday"] = pd.to_datetime(df["dteday"], errors="coerce")
        df["date"] = df["dteday"]
    elif {"yr", "mnth", "day"}.issubset(df.columns):
        df["date"] = pd.to_datetime(
            dict(year=df["yr"] + 2011, month=df["mnth"], day=df["day"]), errors="coerce"
        )
    else:
        df["date"] = pd.NaT
    for c in ["season","yr","mnth","hr","holiday","weekday","workingday","weathersit"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["temp","atemp","hum","windspeed","casual","registered","cnt"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["cnt","hr","season","weathersit","temp","hum","windspeed"])
    df["cnt"] = df["cnt"].clip(lower=0)
    return df

@st.cache_data(show_spinner=False)
def train_models(df):
    # Exclude casual and registered because cnt is their sum (target leakage).
    features = [c for c in [
        "season","yr","mnth","hr","holiday","weekday","workingday",
        "weathersit","temp","atemp","hum","windspeed"
    ] if c in df.columns]
    categorical = [c for c in ["season","yr","mnth","hr","holiday","weekday","workingday","weathersit"] if c in features]
    numeric = [c for c in features if c not in categorical]
    X = df[features].copy()
    y = df["cnt"].copy()

    # Chronological split: first 80% for training, last 20% for testing.
    order = np.arange(len(df))
    split = max(1, int(len(order) * 0.8))
    X_train, X_test = X.iloc[order[:split]], X.iloc[order[split:]]
    y_train, y_test = y.iloc[order[:split]], y.iloc[order[split:]]

    def make_preprocessor(scale_numeric=False):
        transformers = []
        if categorical:
            transformers.append(("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical))
        if numeric:
            num_steps = [("imputer", SimpleImputer(strategy="median"))]
            if scale_numeric:
                num_steps.append(("scaler", StandardScaler()))
            transformers.append(("num", Pipeline(num_steps), numeric))
        return ColumnTransformer(transformers)

    candidates = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree": (DecisionTreeRegressor(max_depth=14, min_samples_leaf=5, random_state=42), False),
        "Random Forest": (RandomForestRegressor(
            n_estimators=180, max_depth=20, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ), False)
    }
    fitted, rows, predictions = {}, [], {}
    for name, (estimator, scale) in candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(scale)), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = np.maximum(0, pipe.predict(X_test))
        fitted[name] = pipe
        predictions[name] = pred
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R²": r2_score(y_test, pred)
        })
    metrics = pd.DataFrame(rows).sort_values("RMSE")
    best_name = metrics.iloc[0]["Model"]
    return fitted, metrics, best_name, X_test, y_test, predictions, features, categorical

def show_header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def season_name(v):
    return {1:"Spring",2:"Summer",3:"Fall",4:"Winter"}.get(int(v), str(v))
def weather_name(v):
    return {1:"Cerah / sedikit berawan",2:"Kabut / berawan",3:"Hujan ringan",4:"Hujan lebat"}.get(int(v), str(v))

st.sidebar.markdown("## 🚲 Bike Sharing")
st.sidebar.caption("Analytics & Demand Prediction")
page = st.sidebar.radio("NAVIGASI", [
    "Overview", "Descriptive Analytics", "Diagnostic Analytics", "Predictive Analytics"
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")
uploaded = st.sidebar.file_uploader("Unggah hour.csv (opsional)", type=["csv"], help="Pilih file hour.csv dari ZIP UCI Bike Sharing Dataset. Jangan unggah day.csv.")
st.sidebar.caption("Gunakan file **hour.csv**. Jika data otomatis sudah termuat, unggah file tidak diperlukan.")
if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
        data_source = "File yang diunggah"
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        st.stop()
else:
    data_source = "UCI Machine Learning Repository"
    try:
        with st.spinner("Mengunduh dataset UCI Bike Sharing..."):
            raw_df = load_from_url()
    except Exception:
        st.warning("Dataset belum dapat diunduh otomatis. Unggah file hour.csv pada sidebar.")
        st.markdown("Unduh dataset dari [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), ekstrak ZIP, lalu unggah **hour.csv**.")
        st.stop()

try:
    df = normalize_data(raw_df)
except Exception as e:
    st.error(f"Format dataset tidak sesuai: {e}")
    st.stop()

st.sidebar.success(f"{len(df):,} baris data siap")
st.sidebar.caption(f"Sumber: {data_source}")

# Shared filters
with st.sidebar.expander("Filter data", expanded=True):
    if "yr" in df.columns:
        year_opts = sorted(df["yr"].dropna().unique().tolist())
        selected_years = st.multiselect("Tahun", year_opts, default=year_opts)
    else:
        selected_years = []
    month_opts = sorted(df["mnth"].dropna().unique().tolist()) if "mnth" in df.columns else []
    selected_months = st.multiselect("Bulan", month_opts, default=month_opts)

filtered = df.copy()
if selected_years and "yr" in filtered.columns:
    filtered = filtered[filtered["yr"].isin(selected_years)]
if selected_months and "mnth" in filtered.columns:
    filtered = filtered[filtered["mnth"].isin(selected_months)]
if filtered.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini.")
    st.stop()

if page == "Overview":
    show_header("Bike Sharing Analytics Dashboard", "Analisis pola penggunaan dan prediksi permintaan sepeda berdasarkan waktu dan kondisi cuaca.")
    total = int(filtered["cnt"].sum())
    avg_hour = filtered["cnt"].mean()
    peak_hour = int(filtered.groupby("hr")["cnt"].mean().idxmax())
    registered_share = (filtered["registered"].sum()/total*100) if "registered" in filtered.columns and total else 0
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Penyewaan", f"{total:,.0f}")
    c2.metric("Rata-rata per jam", f"{avg_hour:,.1f}")
    c3.metric("Jam Tersibuk", f"{peak_hour:02d}:00")
    c4.metric("Porsi Registered", f"{registered_share:.1f}%")
    st.markdown('<div class="section-title">Tren penggunaan sepeda</div>', unsafe_allow_html=True)
    if filtered["date"].notna().any():
        trend = filtered.groupby("date", as_index=False)["cnt"].sum()
        fig = px.line(trend, x="date", y="cnt", labels={"date":"Tanggal","cnt":"Jumlah penyewaan"},
                      title="Total penyewaan sepeda per hari")
        fig.update_traces(line=dict(width=2.5, color=MATCHA))
        fig.update_layout(plot_bgcolor=CREAM, paper_bgcolor=CREAM, font_color=MATCHA_DARK)
        show_plotly(fig, use_container_width=True)
    else:
        hourly = filtered.groupby("hr", as_index=False)["cnt"].mean()
        show_plotly(px.line(hourly,x="hr",y="cnt",markers=True,title="Rata-rata penyewaan per jam"),use_container_width=True)
    a,b = st.columns(2)
    by_season = filtered.groupby("season",as_index=False)["cnt"].mean()
    by_season["Musim"] = by_season["season"].map({1:"Spring",2:"Summer",3:"Fall",4:"Winter"})
    show_plotly(px.bar(by_season,x="Musim",y="cnt",title="Rata-rata penyewaan menurut musim",color_discrete_sequence=[MATCHA]),use_container_width=True)
    if "casual" in filtered.columns and "registered" in filtered.columns:
        mix = pd.DataFrame({"Jenis Pengguna":["Casual","Registered"],"Penyewaan":[filtered["casual"].sum(),filtered["registered"].sum()]})
        show_plotly(px.pie(mix,names="Jenis Pengguna",values="Penyewaan",hole=.55,title="Komposisi pengguna"),use_container_width=True)
    st.markdown('<div class="note">Insight awal: gunakan filter tahun dan bulan di sidebar untuk mengeksplorasi perubahan pola permintaan. KPI dan grafik mengikuti filter yang dipilih.</div>',unsafe_allow_html=True)

elif page == "Descriptive Analytics":
    show_header("Descriptive Analytics", "Ringkasan statistik dan pola umum penyewaan sepeda.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Jumlah observasi",f"{len(filtered):,}")
    c2.metric("Median penyewaan/jam",f"{filtered['cnt'].median():,.0f}")
    c3.metric("Standar deviasi",f"{filtered['cnt'].std():,.1f}")
    a,b = st.columns(2)
    hour = filtered.groupby("hr",as_index=False)["cnt"].mean()
    show_plotly(px.bar(hour,x="hr",y="cnt",title="Rata-rata penyewaan berdasarkan jam",labels={"hr":"Jam","cnt":"Rata-rata penyewaan"},color_discrete_sequence=[MATCHA]),use_container_width=True)
    if "weekday" in filtered.columns:
        weekday = filtered.groupby("weekday",as_index=False)["cnt"].mean()
        weekday["Hari"] = weekday["weekday"].map({0:"Minggu",1:"Senin",2:"Selasa",3:"Rabu",4:"Kamis",5:"Jumat",6:"Sabtu"})
        show_plotly(px.bar(weekday,x="Hari",y="cnt",title="Rata-rata penyewaan berdasarkan hari",color_discrete_sequence=["#A7B89A"]),use_container_width=True)
    a,b = st.columns(2)
    weather = filtered.groupby("weathersit",as_index=False)["cnt"].mean()
    weather["Kondisi cuaca"] = weather["weathersit"].map({1:"Cerah",2:"Berawan/kabut",3:"Hujan ringan",4:"Hujan lebat"})
    show_plotly(px.bar(weather,x="Kondisi cuaca",y="cnt",title="Rata-rata penyewaan menurut cuaca",color_discrete_sequence=[MATCHA]),use_container_width=True)
    if "mnth" in filtered.columns:
        monthly = filtered.groupby("mnth",as_index=False)["cnt"].mean()
        show_plotly(px.line(monthly,x="mnth",y="cnt",markers=True,title="Rata-rata penyewaan berdasarkan bulan",labels={"mnth":"Bulan","cnt":"Rata-rata penyewaan"}),use_container_width=True)
    with st.expander("Lihat statistik deskriptif lengkap"):
        st.dataframe(
            filtered.select_dtypes(include=np.number).describe().T.round(2).style
            .set_properties(**{"background-color": CREAM, "color": MATCHA_DARK})
            .set_table_styles([
                {"selector": "th", "props": [("background-color", SAGE), ("color", MATCHA_DARK), ("font-weight", "bold")]},
                {"selector": "td", "props": [("color", MATCHA_DARK)]}
            ]), use_container_width=True)

elif page == "Diagnostic Analytics":
    show_header("Diagnostic Analytics", "Mengevaluasi hubungan antara waktu, cuaca, dan jumlah penyewaan.")
    numeric = filtered.select_dtypes(include=np.number)
    corr_cols = [c for c in ["cnt","temp","atemp","hum","windspeed","hr","mnth","season","weathersit","workingday"] if c in numeric.columns]
    corr = numeric[corr_cols].corr()
    fig = px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,
                    title="Matriks korelasi variabel numerik")
    show_plotly(fig,use_container_width=True)
    a,b = st.columns(2)
    if "temp" in filtered.columns:
        show_plotly(px.scatter(filtered,x="temp",y="cnt",color="weathersit",opacity=.45,
            title="Temperatur dan jumlah penyewaan",labels={"temp":"Temperatur (skala dataset)","cnt":"Penyewaan","weathersit":"Cuaca"}),use_container_width=True)
    if "hum" in filtered.columns:
        show_plotly(px.scatter(filtered,x="hum",y="cnt",color="weathersit",opacity=.45,
            title="Kelembapan dan jumlah penyewaan",labels={"hum":"Kelembapan (skala dataset)","cnt":"Penyewaan","weathersit":"Cuaca"}),use_container_width=True)
    a,b = st.columns(2)
    show_plotly(px.box(filtered,x="weathersit",y="cnt",title="Sebaran penyewaan berdasarkan cuaca",labels={"weathersit":"Kode cuaca","cnt":"Penyewaan"}),use_container_width=True)
    if "workingday" in filtered.columns:
        wd = filtered.groupby("workingday",as_index=False)["cnt"].mean()
        wd["Kategori"] = wd["workingday"].map({0:"Akhir pekan / libur",1:"Hari kerja"})
        show_plotly(px.bar(wd,x="Kategori",y="cnt",title="Hari kerja dibanding hari libur",color_discrete_sequence=[MATCHA]),use_container_width=True)
    st.markdown('<div class="note"><b>Interpretasi:</b> korelasi menunjukkan kekuatan hubungan statistik, bukan bukti sebab-akibat. Periksa juga pola jam, musim, dan kelompok cuaca sebelum menarik kesimpulan.</div>',unsafe_allow_html=True)

else:
    show_header("Predictive Analytics", "Membangun dan mengevaluasi model untuk memperkirakan permintaan penyewaan sepeda.")
    st.info("Model dilatih menggunakan 80% observasi awal dan diuji pada 20% observasi terakhir secara kronologis. Variabel casual dan registered tidak digunakan sebagai fitur karena keduanya membentuk target cnt (mencegah target leakage).")
    with st.spinner("Melatih dan mengevaluasi model..."):
        fitted, metrics, best_name, X_test, y_test, predictions, features, categorical = train_models(df)
    m1,m2,m3 = st.columns(3)
    best_row = metrics.iloc[0]
    m1.metric("Model terbaik (RMSE)",best_name)
    m2.metric("MAE",f"{best_row['MAE']:.2f}")
    m3.metric("R²",f"{best_row['R²']:.3f}")
    st.markdown("#### Perbandingan performa model")
    st.dataframe(
        metrics.style.format({"MAE":"{:.2f}","RMSE":"{:.2f}","R²":"{:.3f}"})
        .set_properties(**{"background-color": CREAM, "color": MATCHA_DARK})
        .set_table_styles([
            {"selector": "th", "props": [("background-color", SAGE), ("color", MATCHA_DARK), ("font-weight", "bold")]},
            {"selector": "td", "props": [("color", MATCHA_DARK)]}
        ]), use_container_width=True)
    show_plotly(px.bar(metrics,x="Model",y="RMSE",title="Perbandingan RMSE (lebih rendah lebih baik)",color="Model"),use_container_width=True)
    pred = predictions[best_name]
    comparison = pd.DataFrame({"Urutan data uji":np.arange(len(y_test)),"Aktual":y_test.to_numpy(),"Prediksi":pred})
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=comparison["Urutan data uji"],y=comparison["Aktual"],mode="lines",name="Aktual"))
    fig.add_trace(go.Scatter(x=comparison["Urutan data uji"],y=comparison["Prediksi"],mode="lines",name="Prediksi"))
    fig.update_layout(title=f"Aktual vs prediksi — {best_name}",xaxis_title="Urutan observasi pada data uji",yaxis_title="Jumlah penyewaan",plot_bgcolor=CREAM, paper_bgcolor=CREAM, font_color=MATCHA_DARK)
    show_plotly(fig,use_container_width=True)
    st.markdown("#### Simulasi prediksi permintaan")
    st.caption("Masukkan kondisi yang ingin disimulasikan. Temperatur, kelembapan, dan kecepatan angin menggunakan skala ternormalisasi dataset UCI (umumnya 0–1).")
    defaults = {
        "season":1,"yr":1,"mnth":6,"hr":8,"holiday":0,"weekday":1,
        "workingday":1,"weathersit":1,"temp":0.60,"atemp":0.55,"hum":0.60,"windspeed":0.15
    }
    left,right = st.columns(2)
    input_values = {}
    with left:
        input_values["season"] = st.selectbox("Musim",[1,2,3,4],format_func=lambda x:{1:"Spring",2:"Summer",3:"Fall",4:"Winter"}[x],index=0)
        input_values["mnth"] = st.selectbox("Bulan",list(range(1,13)),index=5)
        input_values["hr"] = st.slider("Jam",0,23,8)
        input_values["weekday"] = st.selectbox("Hari (0=Minggu)",list(range(7)),index=1)
        input_values["workingday"] = st.selectbox("Hari kerja?",[1,0],format_func=lambda x:"Ya" if x==1 else "Tidak")
        input_values["holiday"] = st.selectbox("Hari libur resmi?",[0,1])
    with right:
        input_values["weathersit"] = st.selectbox("Kondisi cuaca",[1,2,3,4],format_func=weather_name)
        input_values["temp"] = st.slider("Temperatur (skala 0–1)",0.0,1.0,0.60,0.01)
        input_values["atemp"] = st.slider("Temperatur terasa (skala 0–1)",0.0,1.0,0.55,0.01)
        input_values["hum"] = st.slider("Kelembapan (skala 0–1)",0.0,1.0,0.60,0.01)
        input_values["windspeed"] = st.slider("Kecepatan angin (skala 0–1)",0.0,1.0,0.15,0.01)
        input_values["yr"] = st.selectbox("Tahun dataset",[0,1],format_func=lambda x:"2011" if x==0 else "2012",index=1)
    if st.button("Prediksi jumlah penyewaan",type="primary"):
        sample = pd.DataFrame([{k:v for k,v in input_values.items() if k in features}])
        estimate = max(0,float(fitted[best_name].predict(sample)[0]))
        st.success(f"Estimasi permintaan: **{estimate:,.0f} sepeda per jam**")
        st.caption("Hasil merupakan estimasi model berdasarkan pola historis dataset, bukan jaminan jumlah permintaan aktual.")
    st.markdown("#### Catatan evaluasi")
    st.write("MAE dan RMSE mengukur besar kesalahan prediksi dalam satuan jumlah sepeda per jam. R² menunjukkan proporsi variasi target yang dijelaskan model; nilai mendekati 1 umumnya lebih baik.")

st.markdown("---")
st.caption("Bike Sharing Analytics Dashboard | UCI Bike Sharing Dataset | Dibuat untuk keperluan akademik")
