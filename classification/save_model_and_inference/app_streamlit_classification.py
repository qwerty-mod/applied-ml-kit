import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Classification Inference", layout="wide")
st.title("Инференс модели классификации")

DEFAULT_DIR = Path("artifacts/classification_model")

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
        "Сначала запусти ноутбук `12_save_classification_model_joblib.ipynb`."
    )
    st.stop()

feature_order = meta["feature_order"]
feature_specs = meta["feature_specs"]
target_name = meta.get("target_name", "target")
classes = meta.get("classes", [])
is_binary = bool(meta.get("is_binary", len(classes) == 2))
has_proba = bool(meta.get("has_predict_proba", hasattr(model, "predict_proba")))
metrics = meta.get("metrics", {})

if metrics:
    metric_items = list(metrics.items())[:4]
    cols_m = st.columns(len(metric_items))
    for col_ui, (k, v) in zip(cols_m, metric_items):
        col_ui.metric(k, f"{float(v):.4f}")

threshold = float(meta.get("threshold", 0.5))
if is_binary and has_proba:
    with st.sidebar:
        threshold = st.slider(
            "Порог классификации (для класса 1)",
            min_value=0.05,
            max_value=0.95,
            value=threshold,
            step=0.01,
        )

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
        if has_proba:
            proba = model.predict_proba(df_input)[0]
            model_classes = [str(c) for c in getattr(model, "classes_", classes)]
            if is_binary and len(proba) == 2:
                pos_proba = float(proba[1])
                pred_label = model_classes[1] if pos_proba >= threshold else model_classes[0]
                st.success(f"Прогноз `{target_name}`: **{pred_label}** (вероятность класса `{model_classes[1]}`: **{pos_proba:.4f}**, порог `{threshold:.2f}`)")
            else:
                pred_idx = int(proba.argmax())
                pred_label = model_classes[pred_idx]
                st.success(f"Прогноз `{target_name}`: **{pred_label}** (макс. вероятность: **{float(proba[pred_idx]):.4f}**)")

            proba_df = pd.DataFrame({"class": model_classes, "probability": proba}).set_index("class")
            st.bar_chart(proba_df)
        else:
            pred_label = str(model.predict(df_input)[0])
            st.success(f"Прогноз `{target_name}`: **{pred_label}**")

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
            out_df = df_batch.copy()

            if has_proba:
                probas = model.predict_proba(X_batch)
                model_classes = [str(c) for c in getattr(model, "classes_", classes)]
                if is_binary and probas.shape[1] == 2:
                    pos_proba = probas[:, 1]
                    preds = [model_classes[1] if p >= threshold else model_classes[0] for p in pos_proba]
                    out_df[f"pred_{target_name}"] = preds
                    out_df[f"proba_{model_classes[1]}"] = pos_proba
                else:
                    pred_idx = probas.argmax(axis=1)
                    out_df[f"pred_{target_name}"] = [model_classes[i] for i in pred_idx]
                    for i, cls_name in enumerate(model_classes):
                        out_df[f"proba_{cls_name}"] = probas[:, i]
            else:
                out_df[f"pred_{target_name}"] = model.predict(X_batch)

            st.dataframe(out_df.head(50), use_container_width=True)
            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Скачать прогнозы (CSV)",
                data=csv_bytes,
                file_name=f"predictions_{target_name}.csv",
                mime="text/csv",
            )

# streamlit run app_streamlit_classification.py - запуск
