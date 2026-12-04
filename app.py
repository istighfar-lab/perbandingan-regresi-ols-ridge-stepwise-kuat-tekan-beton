from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Prediksi Kuat Tekan Beton",
    page_icon="🏗️",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "concrete_data.csv"
FEATURES = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplast",
    "coarse",
    "fine",
    "age",
]
FEATURE_LABELS = {
    "cement": "Semen (kg/m³)",
    "slag": "Blast furnace slag (kg/m³)",
    "fly_ash": "Fly ash (kg/m³)",
    "water": "Air (kg/m³)",
    "superplast": "Superplasticizer (kg/m³)",
    "coarse": "Agregat kasar (kg/m³)",
    "fine": "Agregat halus (kg/m³)",
    "age": "Umur beton (hari)",
}
MODEL_NAMES = {
    "OLS": "Regresi Linear Berganda (OLS)",
    "Ridge": "Ridge Regression",
    "Stepwise": "Stepwise Regression (AIC)",
}


@st.cache_data
def load_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    if data.shape[1] != 9:
        raise ValueError(
            f"Dataset harus memiliki 9 kolom, tetapi ditemukan {data.shape[1]}."
        )

    data.columns = FEATURES + ["strength"]
    duplicate_rows_removed = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)
    if data[FEATURES + ["strength"]].isna().any().any():
        raise ValueError("Dataset mengandung nilai kosong.")
    if (data["age"] <= 0).any():
        raise ValueError("Umur beton harus lebih besar dari 0 untuk transformasi log.")

    data["log_age"] = np.log(data["age"])
    return data, duplicate_rows_removed


def stepwise_aic(features, target):
    selected = list(features.columns)

    def calculate_aic(columns):
        design = sm.add_constant(features[columns], has_constant="add")
        return sm.OLS(target, design).fit().aic

    best_aic = calculate_aic(selected)
    while len(selected) > 1:
        candidate_aics = {
            column: calculate_aic([name for name in selected if name != column])
            for column in selected
        }
        removed = min(candidate_aics, key=candidate_aics.get)
        if candidate_aics[removed] >= best_aic:
            break
        selected.remove(removed)
        best_aic = candidate_aics[removed]

    return selected, best_aic


@st.cache_resource
def train_models(data):
    X = data.drop(columns=["strength", "age"])
    y = data["strength"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    ols_model = sm.OLS(
        y_train, sm.add_constant(X_train, has_constant="add")
    ).fit()

    ridge_model = RidgeCV(
        alphas=np.logspace(-3, 3, 50),
        cv=KFold(n_splits=10, shuffle=True, random_state=42),
    ).fit(X_train_scaled, y_train)

    selected_features, stepwise_aic_value = stepwise_aic(X_train_scaled, y_train)
    stepwise_model = LinearRegression().fit(
        X_train_scaled[selected_features], y_train
    )

    predictions = {
        "OLS": ols_model.predict(sm.add_constant(X_test, has_constant="add")),
        "Ridge": ridge_model.predict(X_test_scaled),
        "Stepwise": stepwise_model.predict(X_test_scaled[selected_features]),
    }
    results = pd.DataFrame(
        [
            {
                "Model": model_name,
                "R²": r2_score(y_test, prediction),
                "RMSE": np.sqrt(mean_squared_error(y_test, prediction)),
                "MAE": mean_absolute_error(y_test, prediction),
            }
            for model_name, prediction in predictions.items()
        ]
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "scaler": scaler,
        "ols": ols_model,
        "ridge": ridge_model,
        "stepwise": stepwise_model,
        "selected_features": selected_features,
        "stepwise_aic": stepwise_aic_value,
        "results": results,
    }


def make_prediction(models, values, model_name):
    predictors = pd.DataFrame(
        [
            {
                "cement": values["cement"],
                "slag": values["slag"],
                "fly_ash": values["fly_ash"],
                "water": values["water"],
                "superplast": values["superplast"],
                "coarse": values["coarse"],
                "fine": values["fine"],
                "log_age": np.log(values["age"]),
            }
        ]
    )

    if model_name == "OLS":
        return float(
            models["ols"].predict(sm.add_constant(predictors, has_constant="add"))[0]
        )

    scaled = pd.DataFrame(
        models["scaler"].transform(predictors), columns=predictors.columns
    )
    if model_name == "Ridge":
        return float(models["ridge"].predict(scaled)[0])

    selected = models["selected_features"]
    return float(models["stepwise"].predict(scaled[selected])[0])


try:
    dataset, duplicate_rows_removed = load_data()
    models = train_models(dataset)
except (FileNotFoundError, ValueError) as error:
    st.error(f"Gagal menyiapkan aplikasi: {error}")
    st.stop()

st.title("Prediksi Kuat Tekan Beton")
st.caption(
    "Perbandingan OLS, Ridge Regression, dan Stepwise Regression "
    "berdasarkan komposisi material dan umur beton."
)

dashboard_tab, comparison_tab, prediction_tab, data_tab = st.tabs(
    ["Ringkasan", "Perbandingan Model", "Coba Prediksi", "Dataset"]
)

with dashboard_tab:
    metric_columns = st.columns(4)
    metric_columns[0].metric("Jumlah data bersih", f"{len(dataset):,}")
    metric_columns[1].metric("Duplikat dihapus", f"{duplicate_rows_removed:,}")
    metric_columns[2].metric("Prediktor", "8")
    metric_columns[3].metric(
        "Data uji", f"{int(np.ceil(len(dataset) * 0.25)):,}"
    )

    best_model = models["results"].sort_values("RMSE").iloc[0]
    st.subheader("Hasil utama")
    st.write(
        f"Model dengan RMSE terkecil pada data uji adalah "
        f"**{MODEL_NAMES[best_model['Model']]}** "
        f"(RMSE {best_model['RMSE']:.4f} MPa, R² {best_model['R²']:.4f})."
    )
    st.info(
        "Evaluasi menggunakan pemisahan data latih/uji 75:25 dengan "
        "random_state=42. Standardisasi Ridge dan Stepwise hanya dipelajari "
        "dari data latih."
    )

    st.subheader("Distribusi kuat tekan")
    strength_distribution = pd.cut(dataset["strength"], bins=20).value_counts(
        sort=False
    )
    strength_distribution.index = strength_distribution.index.astype(str)
    st.bar_chart(strength_distribution.rename("Jumlah data"))

    st.subheader("Rata-rata kuat tekan menurut umur")
    mean_by_age = (
        dataset.groupby("age", as_index=False)["strength"]
        .mean()
        .sort_values("age")
        .set_index("age")
    )
    st.line_chart(mean_by_age)

with comparison_tab:
    st.subheader("Metrik pada data uji")
    st.dataframe(
        models["results"].sort_values("RMSE").reset_index(drop=True),
        width="stretch",
        hide_index=True,
    )
    st.bar_chart(models["results"].set_index("Model")[["RMSE", "MAE"]])

    st.subheader("Informasi pemodelan")
    st.write(
        f"- **Ridge:** alpha terpilih = `{models['ridge'].alpha_:.4f}` "
        "dengan validasi silang 10-fold."
    )
    st.write(
        f"- **Stepwise:** prediktor terpilih = "
        f"`{', '.join(models['selected_features'])}`."
    )
    st.write(f"- **AIC Stepwise:** `{models['stepwise_aic']:.2f}`.")

with prediction_tab:
    st.subheader("Masukkan komposisi campuran")
    st.caption(
        "Rentang input dibatasi pada nilai yang ditemukan di dataset. "
        "Prediksi bersifat estimasi model, bukan pengganti pengujian laboratorium."
    )
    form_columns = st.columns(2)
    user_values = {}
    for index, feature in enumerate(FEATURES):
        minimum = float(dataset[feature].min())
        maximum = float(dataset[feature].max())
        default = float(dataset[feature].median())
        step = 1.0 if feature == "age" else 0.1
        with form_columns[index % 2]:
            user_values[feature] = st.number_input(
                FEATURE_LABELS[feature],
                min_value=minimum,
                max_value=maximum,
                value=default,
                step=step,
                format="%.1f",
            )

    selected_model = st.selectbox(
        "Pilih model",
        options=list(MODEL_NAMES),
        format_func=lambda name: MODEL_NAMES[name],
    )
    if st.button("Prediksi kuat tekan", type="primary"):
        estimate = make_prediction(models, user_values, selected_model)
        st.success(f"Estimasi kuat tekan: **{estimate:.2f} MPa**")

with data_tab:
    st.subheader("Statistik deskriptif")
    st.dataframe(
        dataset[FEATURES + ["strength"]].describe().T,
        width="stretch",
    )
    st.subheader("Pratinjau data")
    st.dataframe(dataset[FEATURES + ["strength"]].head(20), width="stretch")
    st.caption(
        "Sumber dataset: Concrete Compressive Strength, UCI Machine Learning "
        f"Repository. Data berisi {len(dataset) + duplicate_rows_removed:,} "
        f"observasi; {duplicate_rows_removed:,} baris duplikat dihapus sebelum "
        "pemodelan."
    )
