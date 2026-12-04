
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import plotly.graph_objects as go

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping


# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Prediksi Saham LSTM",
    page_icon="📈",
    layout="wide"
)


# ==========================================
# TEMA LIQUID GLASS: MIDNIGHT / ELECTRIC BLUE / ORANGE
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --midnight: #080B12;
    --panel: rgba(20, 29, 45, 0.72);
    --panel-strong: rgba(25, 37, 57, 0.88);
    --blue: #268DFF;
    --blue-light: #69B7FF;
    --orange: #FF914D;
    --text: #F2F6FF;
    --muted: #9AAAC2;
}
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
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
    position: relative;
    overflow: hidden;
    padding: 2rem 2.1rem;
    border-radius: 26px;
    border: 1px solid rgba(125,184,255,.24);
    background: linear-gradient(120deg, rgba(25,43,68,.84), rgba(15,23,37,.72));
    box-shadow: 0 18px 55px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.10);
    backdrop-filter: blur(18px);
    margin-bottom: 1.5rem;
}
.glass-hero:after {
    content: "";
    position: absolute;
    width: 240px; height: 240px;
    right: -65px; top: -105px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(38,141,255,.35), transparent 68%);
    pointer-events: none;
}
.eyebrow {
    color: #69B7FF; font-size: .76rem; font-weight: 800;
    letter-spacing: .18em; text-transform: uppercase;
}
.hero-title {
    color: #F5F8FF; font-size: clamp(2rem, 4vw, 3.25rem);
    line-height: 1.08; font-weight: 800; margin: .55rem 0;
}
.hero-subtitle { color: #B7C6DC; font-size: 1rem; max-width: 780px; }
.accent-blue { color: #69B7FF; }
.accent-orange { color: #FF914D; }
.glass-card {
    background: linear-gradient(145deg, rgba(27,40,61,.78), rgba(14,21,34,.78));
    border: 1px solid rgba(135,177,232,.17);
    border-radius: 20px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 12px 35px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.06);
    backdrop-filter: blur(14px);
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(27,43,66,.86), rgba(15,23,37,.86));
    border: 1px solid rgba(105,183,255,.18);
    border-radius: 18px;
    padding: 15px 18px;
    box-shadow: 0 10px 28px rgba(0,0,0,.18);
}
div[data-testid="stMetric"] label { color: #9FB3CF !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #F4F7FF !important; }
.stButton > button, .stDownloadButton > button {
    border: 1px solid rgba(105,183,255,.42);
    border-radius: 12px;
    color: white;
    background: linear-gradient(110deg, #147BE8, #268DFF);
    font-weight: 700;
    box-shadow: 0 8px 24px rgba(38,141,255,.22);
    transition: .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #FF914D; color: white;
    background: linear-gradient(110deg, #197FEA, #FF914D);
    transform: translateY(-1px);
}
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
[data-testid="stFileUploader"] section {
    background: rgba(12,19,31,.78) !important;
    border-color: rgba(105,183,255,.25) !important;
    border-radius: 12px !important;
    color: #F2F6FF !important;
}
[data-testid="stFileUploader"] section {
    border: 1px dashed rgba(105,183,255,.55) !important;
    padding: 1rem;
}
[data-testid="stFileUploader"] section:hover { border-color: #FF914D !important; }
.stAlert {
    background: rgba(25,42,65,.72);
    border: 1px solid rgba(105,183,255,.20);
    border-radius: 14px;
}
hr { border-color: rgba(135,177,232,.16) !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid rgba(105,183,255,.16);
    border-radius: 14px;
    overflow: hidden;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="glass-hero">
  <div class="eyebrow">STOCK ANALYTICS • LSTM ENGINE</div>
  <div class="hero-title">Sistem Prediksi Saham<br><span class="accent-blue">Menggunakan LSTM</span></div>
  <div class="hero-subtitle">
    Analisis data historis, latih model Long Short-Term Memory,
    evaluasi performa, dan hasilkan estimasi harga untuk langkah berikutnya.
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="glass-card">
  <span class="accent-blue"><b>WORKFLOW</b></span>
  &nbsp; Upload dataset <span class="accent-orange">→</span>
  Preprocessing <span class="accent-orange">→</span>
  Training <span class="accent-orange">→</span>
  Evaluasi & Prediksi
</div>
""", unsafe_allow_html=True)


# ==========================================
# 2. SIDEBAR PARAMETER TRAINING
# ==========================================

st.sidebar.header("Pengaturan Training")

epochs = st.sidebar.slider(
    "Jumlah Epoch",
    min_value=10,
    max_value=200,
    value=50,
    step=10
)

batch_size = st.sidebar.selectbox(
    "Batch Size",
    options=[16, 32, 64],
    index=1
)

time_step = st.sidebar.selectbox(
    "Time Step",
    options=[30, 60, 90],
    index=1
)

train_ratio = st.sidebar.slider(
    "Persentase Data Training",
    min_value=70,
    max_value=90,
    value=80,
    step=5
)

st.sidebar.caption(
    "Time Step adalah jumlah data historis "
    "yang digunakan untuk memprediksi satu langkah berikutnya."
)


# ==========================================
# 3. UPLOAD DATASET
# ==========================================

st.header("1. Upload Dataset Saham")

uploaded_file = st.file_uploader(
    "Pilih dataset saham CSV",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        data.columns = (
            data.columns.str.lower().str.strip()
        )

        required_columns = [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]

        if not all(
            col in data.columns
            for col in required_columns
        ):

            st.error(
                "Format dataset tidak sesuai. "
                "Kolom wajib: timestamp, open, high, "
                "low, close, volume."
            )

            st.stop()

        data = data[required_columns].copy()

        # ==================================
        # 4. PREPROCESSING DATA
        # ==================================

        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce"
        )

        features = [
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]

        for col in features:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        data = data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        data = data.dropna(
            subset=required_columns
        )

        data = data.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        # Hapus tanggal duplikat
        data = data.drop_duplicates(
            subset=["timestamp"],
            keep="last"
        ).reset_index(drop=True)

        if len(data) < 100:

            st.error(
                "Dataset minimal harus memiliki "
                "100 baris data setelah preprocessing."
            )

            st.stop()

        if (data[features] < 0).any().any():

            st.error(
                "Harga dan volume tidak boleh negatif."
            )

            st.stop()

        if (data["close"] <= 0).any():

            st.error(
                "Harga penutupan harus lebih besar dari nol."
            )

            st.stop()

        # ==================================
        # 5. MENAMPILKAN DATASET
        # ==================================

        st.header("2. Informasi Dataset")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Jumlah Data",
            f"{len(data):,} baris"
        )

        col2.metric(
            "Tanggal Awal",
            data["timestamp"].iloc[0].strftime("%d-%m-%Y")
        )

        col3.metric(
            "Tanggal Akhir",
            data["timestamp"].iloc[-1].strftime("%d-%m-%Y")
        )

        st.subheader("Preview Dataset")

        st.dataframe(
            data.head(10),
            use_container_width=True
        )

        # ==================================
        # 6. GRAFIK HISTORIS
        # ==================================

        st.subheader("Grafik Historis Harga Saham")

        fig_history = go.Figure()

        fig_history.add_trace(
            go.Scatter(
                x=data["timestamp"],
                y=data["close"],
                mode="lines",
                name="Harga Penutupan"
            )
        )

        fig_history.update_layout(
            xaxis_title="Tanggal",
            yaxis_title="Harga Penutupan",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(12,19,31,0.35)",
            font=dict(color="#D5DFEF"),
            hovermode="x unified"
        )
        fig_history.update_traces(line=dict(color="#268DFF", width=2.8))

        st.plotly_chart(
            fig_history,
            use_container_width=True
        )

        st.divider()

        # ==================================
        # 7. TRAINING MODEL LSTM
        # ==================================

        st.header("3. Training Model LSTM")

        st.write(
            "Model akan dilatih menggunakan dataset "
            "yang telah diunggah."
        )

        if st.button(
            "Mulai Training LSTM",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Sedang melakukan training model LSTM..."
            ):

                # Mengambil data fitur
                values = data[features].values.astype(
                    np.float32
                )

                close_values = data[
                    ["close"]
                ].values.astype(np.float32)

                # Membagi data secara kronologis
                split_index = int(
                    len(data) * train_ratio / 100
                )

                if split_index <= time_step + 10:

                    st.error(
                        "Data training terlalu sedikit "
                        "untuk Time Step yang dipilih."
                    )

                    st.stop()

                # ==================================
                # 8. NORMALISASI DATA
                # ==================================

                feature_scaler = MinMaxScaler()

                target_scaler = MinMaxScaler()

                # Scaler hanya belajar dari data training
                feature_scaler.fit(
                    values[:split_index]
                )

                target_scaler.fit(
                    close_values[:split_index]
                )

                scaled_features = (
                    feature_scaler.transform(values)
                )

                scaled_target = (
                    target_scaler.transform(close_values)
                )

                # ==================================
                # 9. MEMBUAT SEQUENCE LSTM
                # ==================================

                X = []
                y = []
                target_indices = []

                for i in range(
                    time_step,
                    len(data)
                ):

                    X.append(
                        scaled_features[
                            i - time_step:i
                        ]
                    )

                    y.append(
                        scaled_target[i, 0]
                    )

                    target_indices.append(i)

                X = np.array(
                    X,
                    dtype=np.float32
                )

                y = np.array(
                    y,
                    dtype=np.float32
                )

                target_indices = np.array(
                    target_indices
                )

                # Memisahkan sequence training dan testing
                train_mask = (
                    target_indices < split_index
                )

                test_mask = (
                    target_indices >= split_index
                )

                X_train = X[train_mask]
                y_train = y[train_mask]

                X_test = X[test_mask]
                y_test = y[test_mask]

                if len(X_train) < 20 or len(X_test) < 1:

                    st.error(
                        "Jumlah data training atau testing "
                        "tidak mencukupi."
                    )

                    st.stop()

                # ==================================
                # 10. MEMBANGUN ARSITEKTUR LSTM
                # ==================================

                tf.keras.backend.clear_session()

                model = Sequential([
                    Input(
                        shape=(
                            time_step,
                            len(features)
                        )
                    ),

                    LSTM(
                        64,
                        return_sequences=True
                    ),

                    Dropout(0.2),

                    LSTM(32),

                    Dropout(0.2),

                    Dense(16, activation="relu"),

                    Dense(1)
                ])

                model.compile(
                    optimizer="adam",
                    loss="mean_squared_error",
                    metrics=["mae"]
                )

                # ==================================
                # 11. TRAINING MODEL
                # ==================================

                early_stopping = EarlyStopping(
                    monitor="val_loss",
                    patience=10,
                    restore_best_weights=True
                )

                history = model.fit(
                    X_train,
                    y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_split=0.1,
                    shuffle=False,
                    callbacks=[early_stopping],
                    verbose=0
                )

                # ==================================
                # 12. PREDIKSI DATA TESTING
                # ==================================

                predictions_scaled = model.predict(
                    X_test,
                    verbose=0
                )

                predictions = (
                    target_scaler.inverse_transform(
                        predictions_scaled
                    ).flatten()
                )

                actual = (
                    target_scaler.inverse_transform(
                        y_test.reshape(-1, 1)
                    ).flatten()
                )

                # ==================================
                # 13. EVALUASI MODEL
                # ==================================

                mae = mean_absolute_error(
                    actual,
                    predictions
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        actual,
                        predictions
                    )
                )

                # ==================================
                # 14. PREDIKSI BERIKUTNYA
                # ==================================

                last_60 = scaled_features[
                    -time_step:
                ]

                X_next = np.array(
                    [last_60],
                    dtype=np.float32
                )

                next_scaled = model.predict(
                    X_next,
                    verbose=0
                )

                next_prediction = (
                    target_scaler.inverse_transform(
                        next_scaled
                    )[0][0]
                )

                last_close = float(
                    data["close"].iloc[-1]
                )

                difference = (
                    next_prediction - last_close
                )

                percentage = (
                    difference / last_close
                ) * 100

                # ==================================
                # 15. SIMPAN HASIL KE SESSION STATE
                # ==================================

                result_data = pd.DataFrame({
                    "timestamp": data[
                        "timestamp"
                    ].iloc[
                        target_indices[test_mask]
                    ].values,

                    "harga_aktual": actual,

                    "hasil_prediksi": predictions
                })

                training_history = pd.DataFrame({
                    "epoch": range(
                        1,
                        len(history.history["loss"]) + 1
                    ),

                    "loss": history.history["loss"],

                    "val_loss": history.history["val_loss"]
                })

                st.session_state["training_result"] = {
                    "model": model,
                    "feature_scaler": feature_scaler,
                    "target_scaler": target_scaler,
                    "mae": mae,
                    "rmse": rmse,
                    "next_prediction": next_prediction,
                    "last_close": last_close,
                    "difference": difference,
                    "percentage": percentage,
                    "result_data": result_data,
                    "training_history": training_history,
                    "features": features,
                    "time_step": time_step
                }

            st.success(
                "Training model LSTM berhasil diselesaikan!"
            )

        # ==================================
        # 16. MENAMPILKAN HASIL TRAINING
        # ==================================

        if "training_result" in st.session_state:

            result = st.session_state[
                "training_result"
            ]

            st.divider()

            st.header("4. Hasil Evaluasi Model")

            col1, col2 = st.columns(2)

            col1.metric(
                "MAE",
                f"{result['mae']:,.4f}"
            )

            col2.metric(
                "RMSE",
                f"{result['rmse']:,.4f}"
            )

            st.caption(
                "MAE dan RMSE dihitung pada data testing "
                "yang tidak digunakan untuk training. "
                "Semakin kecil nilainya, semakin kecil "
                "rata-rata kesalahan prediksi pada skala harga."
            )

            # ==================================
            # 17. GRAFIK TRAINING
            # ==================================

            st.header("5. Grafik Proses Training")

            history_df = result[
                "training_history"
            ]

            fig_loss = go.Figure()

            fig_loss.add_trace(
                go.Scatter(
                    x=history_df["epoch"],
                    y=history_df["loss"],
                    mode="lines",
                    name="Training Loss"
                )
            )

            fig_loss.add_trace(
                go.Scatter(
                    x=history_df["epoch"],
                    y=history_df["val_loss"],
                    mode="lines",
                    name="Validation Loss"
                )
            )

            fig_loss.update_layout(
                title="Training Loss dan Validation Loss",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(12,19,31,0.35)",
                font=dict(color="#D5DFEF")
            )
            fig_loss.update_traces(line=dict(width=2.6))

            st.plotly_chart(
                fig_loss,
                use_container_width=True
            )

            # ==================================
            # 18. GRAFIK AKTUAL VS PREDIKSI
            # ==================================

            st.header("6. Perbandingan Aktual dan Prediksi")

            result_df = result[
                "result_data"
            ]

            fig_compare = go.Figure()

            fig_compare.add_trace(
                go.Scatter(
                    x=result_df["timestamp"],
                    y=result_df["harga_aktual"],
                    mode="lines",
                    name="Harga Aktual"
                )
            )

            fig_compare.add_trace(
                go.Scatter(
                    x=result_df["timestamp"],
                    y=result_df["hasil_prediksi"],
                    mode="lines",
                    name="Hasil Prediksi"
                )
            )

            fig_compare.update_layout(
                xaxis_title="Tanggal",
                yaxis_title="Harga Penutupan",
                hovermode="x unified",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(12,19,31,0.35)",
                font=dict(color="#D5DFEF")
            )
            fig_compare.update_traces(line=dict(width=2.6))

            st.plotly_chart(
                fig_compare,
                use_container_width=True
            )

            # ==================================
            # 19. PREDIKSI HARGA BERIKUTNYA
            # ==================================

            st.header("7. Prediksi Harga Berikutnya")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Harga Penutupan Terakhir",
                f"Rp{result['last_close']:,.2f}"
            )

            col2.metric(
                "Prediksi Berikutnya",
                f"Rp{result['next_prediction']:,.2f}"
            )

            col3.metric(
                "Perubahan Prediksi",
                f"{result['percentage']:.2f}%",
                delta=f"Rp{result['difference']:,.2f}"
            )

            # ==================================
            # 20. TABEL HASIL PREDIKSI
            # ==================================

            st.header("8. Tabel Hasil Prediksi")

            st.dataframe(
                result_df,
                use_container_width=True
            )

            # ==================================
            # 21. DOWNLOAD HASIL
            # ==================================

            csv_result = result_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Hasil Prediksi CSV",
                data=csv_result,
                file_name="hasil_prediksi_saham.csv",
                mime="text/csv"
            )

            # ==================================
            # 22. DOWNLOAD MODEL
            # ==================================

            model_bytes = None

            import tempfile
            import os

            with tempfile.NamedTemporaryFile(
                suffix=".keras",
                delete=False
            ) as temp_model:

                temp_path = temp_model.name

            try:

                result["model"].save(temp_path)

                with open(temp_path, "rb") as file:

                    model_bytes = file.read()

            finally:

                if os.path.exists(temp_path):

                    os.remove(temp_path)

            st.download_button(
                label="Download Model LSTM",
                data=model_bytes,
                file_name="model_lstm_baru.keras",
                mime="application/octet-stream"
            )

            st.info(
                "Model telah dilatih berdasarkan dataset "
                "yang diunggah. Prediksi merupakan estimasi "
                "berdasarkan pola historis, bukan jaminan "
                "harga saham di masa mendatang."
            )

    except Exception as e:

        st.error(
            f"Terjadi kesalahan: {str(e)}"
        )

else:

    st.info(
        "Silakan upload dataset saham CSV untuk memulai."
    )
