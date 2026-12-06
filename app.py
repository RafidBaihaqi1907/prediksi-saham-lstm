import io
import os
import pickle
import zipfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Prediksi Saham LSTM",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_ZIP_PATH = BASE_DIR / "model_saham_BBRI.zip"
FEATURES = ["open", "high", "low", "close", "volume"]
REQUIRED_COLUMNS = ["timestamp"] + FEATURES


# =========================================================
# 2. TEMA LIQUID GLASS
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --midnight: #080B12;
        --blue: #268DFF;
        --blue-light: #69B7FF;
        --orange: #FF914D;
        --text: #F2F6FF;
        --muted: #9AAAC2;
    }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 12% 5%, rgba(38,141,255,.17), transparent 30%),
          radial-gradient(circle at 88% 12%, rgba(255,145,77,.10), transparent 26%),
          linear-gradient(135deg, #070A10 0%, #0B1220 52%, #080B12 100%);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(8,11,18,.55); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(14,22,36,.96), rgba(8,12,20,.98));
        border-right: 1px solid rgba(105,183,255,.16);
    }
    [data-testid="stSidebar"] > div { background: transparent; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
    h1, h2, h3 { color: #F4F7FF !important; letter-spacing: -0.035em; }
    p, label, .stMarkdown { color: #D5DFEF; }
    small, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
    .glass-hero {
        position: relative; overflow: hidden; padding: 2rem 2.1rem;
        border-radius: 26px; border: 1px solid rgba(125,184,255,.24);
        background: linear-gradient(120deg, rgba(25,43,68,.84), rgba(15,23,37,.72));
        box-shadow: 0 18px 55px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.10);
        backdrop-filter: blur(18px); margin-bottom: 1.5rem;
    }
    .glass-hero:after {
        content: ""; position: absolute; width: 240px; height: 240px;
        right: -65px; top: -105px; border-radius: 50%;
        background: radial-gradient(circle, rgba(38,141,255,.35), transparent 68%);
        pointer-events: none;
    }
    .eyebrow { color: #69B7FF; font-size: .76rem; font-weight: 800; letter-spacing: .18em; }
    .hero-title {
        color: #F5F8FF; font-size: clamp(2rem, 4vw, 3.25rem);
        line-height: 1.08; font-weight: 800; margin: .55rem 0;
    }
    .hero-subtitle { color: #B7C6DC; font-size: 1rem; max-width: 780px; }
    .accent-blue { color: #69B7FF; }
    .accent-orange { color: #FF914D; }
    .glass-card {
        background: linear-gradient(145deg, rgba(27,40,61,.78), rgba(14,21,34,.78));
        border: 1px solid rgba(135,177,232,.17); border-radius: 20px;
        padding: 1.15rem 1.25rem; box-shadow: 0 12px 35px rgba(0,0,0,.20);
        backdrop-filter: blur(14px);
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(27,43,66,.86), rgba(15,23,37,.86));
        border: 1px solid rgba(105,183,255,.18); border-radius: 18px;
        padding: 15px 18px; box-shadow: 0 10px 28px rgba(0,0,0,.18);
    }
    div[data-testid="stMetric"] label { color: #9FB3CF !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #F4F7FF !important; }
    .stButton > button, .stDownloadButton > button {
        border: 1px solid rgba(105,183,255,.42); border-radius: 12px;
        color: white; background: linear-gradient(110deg, #147BE8, #268DFF);
        font-weight: 700; box-shadow: 0 8px 24px rgba(38,141,255,.22);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #FF914D; color: white;
        background: linear-gradient(110deg, #197FEA, #FF914D);
    }
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
    [data-testid="stFileUploader"] section {
        background: rgba(12,19,31,.78) !important;
        border-color: rgba(105,183,255,.25) !important;
        border-radius: 12px !important; color: #F2F6FF !important;
    }
    [data-testid="stFileUploader"] section { border: 1px dashed rgba(105,183,255,.55) !important; }
    .stAlert { background: rgba(25,42,65,.72); border: 1px solid rgba(105,183,255,.20); border-radius: 14px; }
    hr { border-color: rgba(135,177,232,.16) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="glass-hero">
      <div class="eyebrow">STOCK ANALYTICS • LSTM ENGINE</div>
      <div class="hero-title">Sistem Prediksi Saham<br><span class="accent-blue">Menggunakan LSTM</span></div>
      <div class="hero-subtitle">
        Unggah data historis, gunakan model hasil eksperimen, atau latih ulang
        model LSTM dengan dataset milik sendiri.
      </div>
    </div>
    <div class="glass-card">
      <span class="accent-blue"><b>WORKFLOW</b></span>
      &nbsp; Upload dataset <span class="accent-orange">→</span>
      Preprocessing <span class="accent-orange">→</span>
      Prediksi / Training <span class="accent-orange">→</span>
      Evaluasi
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. FUNGSI BANTUAN
# =========================================================
def load_csv(uploaded_file):
    """Baca CSV dan samakan nama kolom yang umum digunakan."""
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.astype(str).str.lower().str.strip()

    aliases = {
        "date": "timestamp",
        "datetime": "timestamp",
        "time": "timestamp",
        "tanggal": "timestamp",
        "adj close": "close",
        "adj_close": "close",
    }
    df = df.rename(columns=aliases)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Kolom CSV belum lengkap. Kolom yang belum ditemukan: "
            + ", ".join(missing)
            + ". Kolom wajib: timestamp, open, high, low, close, volume."
        )

    df = df[REQUIRED_COLUMNS].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last")
    df = df.reset_index(drop=True)

    if len(df) < 40:
        raise ValueError("Dataset terlalu sedikit. Minimal 40 baris data valid.")
    if (df[FEATURES] < 0).any().any():
        raise ValueError("Nilai harga dan volume tidak boleh negatif.")
    if (df["close"] <= 0).any():
        raise ValueError("Harga close harus lebih besar dari nol.")

    return df


def make_sequences(scaled_features, scaled_target, time_step):
    X, y, target_indices = [], [], []
    for i in range(time_step, len(scaled_features)):
        X.append(scaled_features[i - time_step:i])
        y.append(scaled_target[i, 0])
        target_indices.append(i)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(target_indices, dtype=int),
    )


def inverse_target(scaler, values):
    values = np.asarray(values).reshape(-1, 1)
    return scaler.inverse_transform(values).flatten()


def read_model_bundle(zip_bytes):
    """Muat model dan dua scaler dari ZIP hasil ekspor Colab."""
    required_files = {
        "model_lstm_BBRI_terbaik.keras",
        "feature_scaler.pkl",
        "target_scaler.pkl",
    }

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        found = {}
        for required in required_files:
            matches = [name for name in names if Path(name).name == required]
            if not matches:
                raise FileNotFoundError(
                    f"File {required} tidak ditemukan di dalam ZIP."
                )
            found[required] = matches[0]

            model_bytes = zf.read(found["model_lstm_BBRI_terbaik.keras"])
        feature_scaler = pickle.loads(zf.read(found["feature_scaler.pkl"]))
        target_scaler = pickle.loads(zf.read(found["target_scaler.pkl"]))

    # Keras memerlukan path file untuk memuat arsip .keras.
    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as temp_model:
        temp_model.write(model_bytes)
        temp_path = temp_model.name

    try:
        model = tf.keras.models.load_model(temp_path, compile=False)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return model, feature_scaler, target_scaler


def predict_with_saved_model(df, model, feature_scaler, target_scaler):
    """Evaluasi model tersimpan dan prediksi satu langkah berikutnya."""
    input_shape = model.input_shape
    model_time_step = int(input_shape[1])
    model_features = int(input_shape[2])

    if model_features != len(FEATURES):
        raise ValueError(
            f"Model mengharapkan {model_features} fitur, sedangkan aplikasi "
            f"menyediakan {len(FEATURES)} fitur OHLCV."
        )
    if len(df) <= model_time_step:
        raise ValueError(
            f"Dataset harus memiliki lebih dari {model_time_step} baris "
            "untuk model ini."
        )
    if getattr(feature_scaler, "n_features_in_", len(FEATURES)) != len(FEATURES):
        raise ValueError("Jumlah fitur pada feature_scaler tidak cocok dengan OHLCV.")

    values = df[FEATURES].to_numpy(dtype=np.float32)
    scaled_features = feature_scaler.transform(values)

    # Model dievaluasi pada seluruh sequence setelah periode awal.
    X_all = np.asarray(
        [scaled_features[i - model_time_step:i]
         for i in range(model_time_step, len(df))],
        dtype=np.float32,
    )
    pred_scaled = model.predict(X_all, verbose=0).reshape(-1)
    predictions = inverse_target(target_scaler, pred_scaled)
    actual = df["close"].iloc[model_time_step:].to_numpy(dtype=float)

    last_sequence = scaled_features[-model_time_step:]
    next_scaled = model.predict(
        np.asarray([last_sequence], dtype=np.float32),
        verbose=0,
    ).reshape(-1)
    next_prediction = float(inverse_target(target_scaler, next_scaled)[0])

    result_df = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[model_time_step:].to_numpy(),
        "harga_aktual": actual,
        "hasil_prediksi": predictions,
    })

    return {
        "time_step": model_time_step,
        "result_data": result_df,
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "next_prediction": next_prediction,
        "last_close": float(df["close"].iloc[-1]),
    }


def train_new_model(df, epochs, batch_size, time_step, train_ratio):
    """Latih model baru dari CSV yang diunggah."""
    values = df[FEATURES].to_numpy(dtype=np.float32)
    close_values = df[["close"]].to_numpy(dtype=np.float32)

    split_index = int(len(df) * train_ratio / 100)
    if split_index <= time_step + 10:
        raise ValueError(
            "Data training terlalu sedikit untuk Time Step dan rasio training ini."
        )

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(values[:split_index])
    target_scaler.fit(close_values[:split_index])

    scaled_features = feature_scaler.transform(values)
    scaled_target = target_scaler.transform(close_values)

    X, y, target_indices = make_sequences(
        scaled_features, scaled_target, time_step
    )
    train_mask = target_indices < split_index
    test_mask = target_indices >= split_index

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    if len(X_train) < 20 or len(X_test) < 1:
        raise ValueError("Jumlah data training/testing tidak mencukupi.")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    model = Sequential([
        Input(shape=(time_step, len(FEATURES))),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"],
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        shuffle=False,
        callbacks=[early_stopping],
        verbose=0,
    )

    pred_scaled = model.predict(X_test, verbose=0).reshape(-1)
    predictions = inverse_target(target_scaler, pred_scaled)
    actual = inverse_target(target_scaler, y_test)

    next_scaled = model.predict(
        np.asarray([scaled_features[-time_step:]], dtype=np.float32),
        verbose=0,
    ).reshape(-1)
    next_prediction = float(inverse_target(target_scaler, next_scaled)[0])

    result_df = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[target_indices[test_mask]].to_numpy(),
        "harga_aktual": actual,
        "hasil_prediksi": predictions,
    })

    history_df = pd.DataFrame({
        "epoch": range(1, len(history.history["loss"]) + 1),
        "loss": history.history["loss"],
        "val_loss": history.history["val_loss"],
    })

    return {
        "model": model,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "next_prediction": next_prediction,
        "last_close": float(df["close"].iloc[-1]),
        "result_data": result_df,
        "training_history": history_df,
        "time_step": time_step,
    }


def make_download_bundle(model, feature_scaler, target_scaler):
    """Buat ZIP berisi model dan scaler agar bisa dipakai kembali."""
    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as temp_model:
        temp_path = temp_model.name

    try:
        model.save(temp_path)
        model_bytes = Path(temp_path).read_bytes()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model_lstm_BBRI_terbaik.keras", model_bytes)
        zf.writestr("feature_scaler.pkl", pickle.dumps(feature_scaler))
        zf.writestr("target_scaler.pkl", pickle.dumps(target_scaler))
    output.seek(0)
    return output.getvalue()


def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(12,19,31,0.35)",
        font=dict(color="#D5DFEF"),
        hovermode="x unified",
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


# =========================================================
# 4. SIDEBAR
# =========================================================
st.sidebar.header("Pengaturan Training")
epochs = st.sidebar.slider("Jumlah Epoch Maksimum", 10, 200, 50, 10)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64], index=1)
time_step = st.sidebar.selectbox("Time Step Training Ulang", [30, 60, 90], index=0)
train_ratio = st.sidebar.slider("Persentase Data Training", 70, 90, 80, 5)

st.sidebar.caption(
    "Pengaturan ini hanya digunakan pada fitur Training Ulang. "
    "Model hasil Colab memakai time step sesuai bentuk input model yang tersimpan."
)


# =========================================================
# 5. UPLOAD DATA
# =========================================================
st.header("1. Upload Dataset Saham")
uploaded_file = st.file_uploader(
    "Pilih dataset saham dalam format CSV",
    type=["csv"],
    help="Kolom wajib: timestamp, open, high, low, close, volume. "
         "Kolom tanggal/date juga akan dikenali.",
)

if uploaded_file is None:
    st.info("Silakan unggah file CSV untuk memulai analisis.")
    st.stop()

try:
    data = load_csv(uploaded_file)
except Exception as exc:
    st.error(f"Gagal membaca dataset: {exc}")
    st.stop()

st.header("2. Informasi Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Data Valid", f"{len(data):,} baris")
c2.metric("Tanggal Awal", data["timestamp"].iloc[0].strftime("%d-%m-%Y"))
c3.metric("Tanggal Akhir", data["timestamp"].iloc[-1].strftime("%d-%m-%Y"))

with st.expander("Lihat preview dataset", expanded=False):
    st.dataframe(data.head(15), use_container_width=True)

fig_history = go.Figure()
fig_history.add_trace(go.Scatter(
    x=data["timestamp"],
    y=data["close"],
    mode="lines",
    name="Harga Penutupan",
    line=dict(color="#268DFF", width=2.8),
))
fig_history.update_layout(
    title="Grafik Historis Harga Penutupan",
    xaxis_title="Tanggal",
    yaxis_title="Harga Penutupan",
)
st.plotly_chart(style_chart(fig_history), use_container_width=True)

st.divider()


# =========================================================
# 6. PILIH MODE
# =========================================================
st.header("3. Pilih Metode")
tab_saved, tab_train = st.tabs([
    "Gunakan Model Hasil Colab",
    "Training Ulang dengan Dataset",
])

with tab_saved:
    st.markdown(
        "Gunakan model terbaik yang diekspor dari Google Colab. "
        "Pastikan ZIP berisi model dan kedua scaler dari proses training yang sama."
    )

    if not MODEL_ZIP_PATH.exists():
        st.error(
            "File model_saham_BBRI.zip belum ditemukan di folder aplikasi. "
            "Tambahkan file tersebut ke repository GitHub, sejajar dengan app.py."
        )
    else:
        if st.button(
            "Jalankan Prediksi dengan Model Colab",
            type="primary",
            use_container_width=True,
            key="predict_saved",
        ):
            try:
                with st.spinner("Memuat model Colab dan menghitung prediksi..."):
                    model, feature_scaler, target_scaler = read_model_bundle(
                        MODEL_ZIP_PATH.read_bytes()
                    )
                    saved_result = predict_with_saved_model(
                        data, model, feature_scaler, target_scaler
                    )
                    st.session_state["saved_result"] = saved_result
                st.success("Prediksi dengan model hasil Colab selesai.")
            except Exception as exc:
                st.error(f"Model Colab gagal digunakan: {exc}")

    if "saved_result" in st.session_state:
        result = st.session_state["saved_result"]
        st.subheader("Hasil Evaluasi Model Colab")
        a, b, c = st.columns(3)
        a.metric("MAE", f"{result['mae']:,.2f}")
        b.metric("RMSE", f"{result['rmse']:,.2f}")
        c.metric("Time Step Model", str(result["time_step"]))

        st.caption(
            "Metrik dihitung pada seluruh sequence yang tersedia di CSV unggahan. "
            "Jika CSV yang diunggah juga merupakan data training model, metrik ini "
            "bukan evaluasi independen pada data baru."
        )

        saved_df = result["result_data"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=saved_df["timestamp"], y=saved_df["harga_aktual"],
            mode="lines", name="Harga Aktual",
        ))
        fig.add_trace(go.Scatter(
            x=saved_df["timestamp"], y=saved_df["hasil_prediksi"],
            mode="lines", name="Prediksi Model",
        ))
        fig.update_layout(
            title="Perbandingan Harga Aktual dan Prediksi Model Colab",
            xaxis_title="Tanggal",
            yaxis_title="Harga Penutupan",
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

        difference = result["next_prediction"] - result["last_close"]
        percentage = difference / result["last_close"] * 100
        p1, p2, p3 = st.columns(3)
        p1.metric("Harga Penutupan Terakhir", f"Rp{result['last_close']:,.2f}")
        p2.metric("Prediksi Langkah Berikutnya", f"Rp{result['next_prediction']:,.2f}")
        p3.metric("Perubahan Prediksi", f"{percentage:.2f}%", delta=f"Rp{difference:,.2f}")

        st.dataframe(saved_df, use_container_width=True)
        st.download_button(
            "Download Hasil Prediksi CSV",
            data=saved_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_model_colab.csv",
            mime="text/csv",
            key="download_saved_csv",
        )


with tab_train:
    st.markdown(
        "Fitur ini membuat model baru dari CSV yang diunggah. "
        "Model dan scaler hasil training dapat diunduh sebagai satu ZIP."
    )

    if st.button(
        "Mulai Training Ulang LSTM",
        type="primary",
        use_container_width=True,
        key="train_new",
    ):
        try:
            progress = st.progress(0, text="Menyiapkan data...")
            with st.spinner("Model sedang dilatih. Waktu proses bergantung pada ukuran dataset."):
                progress.progress(15, text="Preprocessing dan normalisasi data...")
                new_result = train_new_model(
                    data, epochs, batch_size, time_step, train_ratio
                )
                progress.progress(100, text="Training selesai.")
                st.session_state["new_training_result"] = new_result
            st.success("Training ulang berhasil diselesaikan.")
        except Exception as exc:
            st.error(f"Training gagal: {exc}")

    if "new_training_result" in st.session_state:
        result = st.session_state["new_training_result"]

        st.subheader("Hasil Evaluasi Training Ulang")
        a, b, c = st.columns(3)
        a.metric("MAE", f"{result['mae']:,.2f}")
        b.metric("RMSE", f"{result['rmse']:,.2f}")
        c.metric("Time Step", str(result["time_step"]))

        st.caption(
            "Metrik dihitung pada bagian testing berdasarkan pembagian kronologis "
            "data sesuai rasio training yang dipilih."
        )

        st.subheader("Grafik Training dan Validation Loss")
        hist = result["training_history"]
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(
            x=hist["epoch"], y=hist["loss"],
            mode="lines", name="Training Loss",
        ))
        fig_loss.add_trace(go.Scatter(
            x=hist["epoch"], y=hist["val_loss"],
            mode="lines", name="Validation Loss",
        ))
        fig_loss.update_layout(
            title="Training Loss dan Validation Loss",
            xaxis_title="Epoch",
            yaxis_title="Loss",
        )
        st.plotly_chart(style_chart(fig_loss), use_container_width=True)

        st.subheader("Perbandingan Aktual dan Prediksi")
        new_df = result["result_data"]
        fig_compare = go.Figure()
        fig_compare.add_trace(go.Scatter(
            x=new_df["timestamp"], y=new_df["harga_aktual"],
            mode="lines", name="Harga Aktual",
        ))
        fig_compare.add_trace(go.Scatter(
            x=new_df["timestamp"], y=new_df["hasil_prediksi"],
            mode="lines", name="Hasil Prediksi",
        ))
        fig_compare.update_layout(
            title="Harga Aktual vs Hasil Prediksi pada Data Testing",
            xaxis_title="Tanggal",
            yaxis_title="Harga Penutupan",
        )
        st.plotly_chart(style_chart(fig_compare), use_container_width=True)

        difference = result["next_prediction"] - result["last_close"]
        percentage = difference / result["last_close"] * 100
        p1, p2, p3 = st.columns(3)
        p1.metric("Harga Penutupan Terakhir", f"Rp{result['last_close']:,.2f}")
        p2.metric("Prediksi Langkah Berikutnya", f"Rp{result['next_prediction']:,.2f}")
        p3.metric("Perubahan Prediksi", f"{percentage:.2f}%", delta=f"Rp{difference:,.2f}")

        st.subheader("Tabel Hasil Prediksi")
        st.dataframe(new_df, use_container_width=True)

        st.download_button(
            "Download Hasil Prediksi CSV",
            data=new_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_training_ulang.csv",
            mime="text/csv",
            key="download_new_csv",
        )

        try:
            bundle = make_download_bundle(
                result["model"],
                result["feature_scaler"],
                result["target_scaler"],
            )
            st.download_button(
                "Download Model + Scaler (ZIP)",
                data=bundle,
                file_name="model_saham_hasil_training.zip",
                mime="application/zip",
                key="download_model_bundle",
            )
        except Exception as exc:
            st.warning(f"Model berhasil dilatih, tetapi ZIP gagal dibuat: {exc}")

st.divider()
st.caption(
    "Catatan: hasil prediksi merupakan estimasi berdasarkan pola historis, "
    "bukan jaminan pergerakan harga saham di masa mendatang."
)
