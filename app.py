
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

st.title("📈 Sistem Prediksi Saham Menggunakan LSTM")

st.write(
    "Aplikasi prediksi harga saham menggunakan "
    "metode Long Short-Term Memory (LSTM)."
)

st.info(
    "Upload dataset saham, lakukan training model, "
    "evaluasi performa, dan prediksi harga berikutnya."
)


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
            template="plotly_white",
            hovermode="x unified"
        )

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
                template="plotly_white"
            )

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
                template="plotly_white"
            )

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
