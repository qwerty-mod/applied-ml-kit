import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Regression Inference", layout="wide")
st.title("Инференс модели регрессии")

DEFAULT_DIR = Path("artifacts/regression_model")

with st.sidebar:
    st.header("Артефакты модели")
    artifact_dir_str = st.text_input("Папка с моделью", value=str(DEFAULT_DIR))
    artifact_dir = Path(artifact_dir_str)

@st.cache_resource
def load_artifacts(folder: Path):
    model_path = folder / "model_pipeline.joblib"
    meta_path = folder / "model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        return None, None
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, meta

model, meta = load_artifacts(artifact_dir)

if model is None or meta is None:
    st.error(
        f"Не найдены артефакты в `{artifact_dir}`. "
        "Сначала запусти ноутбук `11_save_regression_model_joblib.ipynb`."
    )
    st.stop()

feature_order = meta["feature_order"]
feature_specs = meta["feature_specs"]
target_name = meta.get("target_name", "target")
metrics = meta.get("metrics", {})

if metrics:
    c1, c2, c3 = st.columns(3)
    c1.metric("Test RMSE", f"{metrics.get('test_rmse', 0):.4f}")
    c2.metric("Test MAE", f"{metrics.get('test_mae', 0):.4f}")
    c3.metric("Test R²", f"{metrics.get('test_r2', 0):.4f}")

tab_single, tab_batch = st.tabs(["Один объект (форма)", "Пакетный прогноз (CSV)"])

with tab_single:
    st.subheader("Ввод признаков")
    input_data = {}
    cols_ui = st.columns(2)

    for idx, col in enumerate(feature_order):
        spec = feature_specs.get(col, {"dtype": "numeric", "default": 0.0})
        container = cols_ui[idx % 2]
        if spec.get("dtype") == "categorical" and spec.get("options"):
            default_val = spec.get("default", spec["options"][0])
            option_idx = spec["options"].index(default_val) if default_val in spec["options"] else 0
            input_data[col] = container.selectbox(col, options=spec["options"], index=option_idx)
        else:
            default_val = float(spec.get("default", 0.0))
            min_val = float(spec.get("min", default_val - 10.0))
            max_val = float(spec.get("max", default_val + 10.0))
            if min_val == max_val:
                max_val = min_val + 1.0
            step = (max_val - min_val) / 100.0
            input_data[col] = container.number_input(
                col,
                value=default_val,
                min_value=min_val,
                max_value=max_val,
                step=float(step) if step > 0 else 0.01,
                format="%.4f",
            )

    if st.button("Рассчитать прогноз", type="primary"):
        df_input = pd.DataFrame([input_data])[feature_order]
        pred = float(model.predict(df_input)[0])
        st.success(f"Прогноз `{target_name}`: **{pred:.4f}**")

with tab_batch:
    st.subheader("Загрузка CSV для пакетного инференса")
    st.caption(f"Ожидаемые колонки: `{', '.join(feature_order)}`")
    uploaded = st.file_uploader("Выбери CSV-файл", type=["csv"])

    if uploaded is not None:
        df_batch = pd.read_csv(uploaded)
        missing = [c for c in feature_order if c not in df_batch.columns]
        if missing:
            st.error(f"В файле не хватает колонок: {missing}")
        else:
            X_batch = df_batch[feature_order].copy()
            preds = model.predict(X_batch)
            out_df = df_batch.copy()
            out_df[f"pred_{target_name}"] = preds
            st.dataframe(out_df.head(50), use_container_width=True)

            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Скачать прогнозы (CSV)",
                data=csv_bytes,
                file_name=f"predictions_{target_name}.csv",
                mime="text/csv",
            )
# streamlit run app_streamlit_regression.py - запуск
