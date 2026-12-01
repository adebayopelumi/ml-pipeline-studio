import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import joblib
import io
from pathlib import Path

from src.utils.config import load_config
from src.data.preprocess import load_preprocessor
from src.data.load_data import clean_raw_data
from app import theme


def _user_dir() -> Path:
    username = st.session_state.get("username", "default")
    return Path("models") / username


def _load_artifacts():
    user_dir   = _user_dir()
    model_path = user_dir / "model.joblib"
    pre_path   = user_dir / "preprocessor.joblib"
    le_path    = user_dir / "label_encoder.joblib"

    if not model_path.exists():
        return None, None, None

    model         = joblib.load(model_path)
    preprocessor  = load_preprocessor(str(pre_path))
    label_encoder = joblib.load(le_path) if le_path.exists() else None
    return model, preprocessor, label_encoder


def render():
    model, preprocessor, label_encoder = _load_artifacts()

    meta = []
    if model is not None:
        algo = theme.algo_info(st.session_state.get("last_algorithm"),
                               st.session_state.get("last_problem_type"))
        meta.append(f"<b>{theme.esc(algo['name'])}</b>")
        if st.session_state.get("last_target"):
            meta.append(f"predicting {theme.esc(st.session_state['last_target'])}")
    theme.hero("Predict", "Predict", "Run a single prediction or score an entire CSV file.",
               meta, user=st.session_state.get("name"))

    if model is None:
        st.markdown(
            '<div class="ps-empty"><b>No model to play yet</b>'
            "<span>Train a model first — it will show up here, ready to score new data.</span></div>",
            unsafe_allow_html=True,
        )
        if st.button("Go to Train", type="primary", key="predict_to_train"):
            st.session_state["page"] = "Train"
            st.session_state["_scroll_reset"] = True
            st.rerun()
        return

    st.write("")

    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction (CSV)"])

    # ── Single prediction ─────────────────────────────────────────────────────
    with tab1:
        st.subheader("Enter feature values")

        try:
            feature_names = preprocessor.get_feature_names_out()
            # Get original feature names from transformers
            num_features = preprocessor.transformers_[0][2]
            cat_features = preprocessor.transformers_[1][2]
        except Exception:
            st.error("Could not read feature names from preprocessor.")
            return

        input_data = {}
        cols = st.columns(2)

        for i, feat in enumerate(num_features):
            with cols[i % 2]:
                input_data[feat] = st.number_input(feat, value=0.0, format="%.2f")

        for i, feat in enumerate(cat_features):
            with cols[i % 2]:
                # Get unique values from the encoder
                try:
                    encoder = preprocessor.named_transformers_["cat"]["encoder"]
                    feat_idx = cat_features.index(feat)
                    choices = encoder.categories_[feat_idx].tolist()
                except Exception:
                    choices = []
                if choices:
                    input_data[feat] = st.selectbox(feat, choices)
                else:
                    input_data[feat] = st.text_input(feat)

        st.divider()
        predict_btn = st.button("Run Prediction", type="primary")

        if predict_btn:
            try:
                input_df = pd.DataFrame([input_data])
                processed = preprocessor.transform(input_df)
                prediction = int(model.predict(processed)[0])
                predicted_label = label_encoder.inverse_transform([prediction])[0] \
                    if label_encoder else prediction

                is_classifier = hasattr(model, "predict_proba")
                if is_classifier:
                    probability = float(model.predict_proba(processed)[0][prediction])
                    label = str(predicted_label)

                    st.session_state["pipe_predicted"] = True
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Prediction", label)
                    col2.metric("Confidence", f"{probability:.1%}")
                    col3.metric("Risk Level", "High" if probability > 0.6 else "Medium" if probability > 0.35 else "Low")

                    # Probability gauge
                    import plotly.graph_objects as go
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        title={"text": "Predicted Probability", "font": {"color": "rgba(255,255,255,0.85)"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "rgba(255,255,255,0.5)"},
                            "bar": {"color": theme.NEGATIVE if probability > 0.5 else theme.GREEN},
                            "bgcolor": "rgba(255,255,255,0.04)",
                            "bordercolor": "rgba(255,255,255,0.15)",
                            "steps": [
                                {"range": [0, 35],  "color": "rgba(30,215,96,0.14)"},
                                {"range": [35, 60], "color": "rgba(255,164,43,0.14)"},
                                {"range": [60, 100],"color": "rgba(243,114,127,0.14)"},
                            ],
                        },
                        number={"suffix": "%", "font": {"color": "#ffffff"}},
                    ))
                    fig.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": False})

                else:
                    predicted_value = float(model.predict(processed)[0])
                    st.session_state["pipe_predicted"] = True
                    st.metric("Predicted Value", f"{predicted_value:,.2f}")

                # ── SHAP waterfall for this prediction ───────────────────────
                try:
                    import plotly.graph_objects as go
                    import numpy as np
                    from src.explainability.shap_explainer import compute_shap_single

                    # Which class to explain: the positive class for yes/no models,
                    # the predicted class when there are more than two.
                    class_index, explained = None, None
                    classes = getattr(model, "classes_", None)
                    if classes is not None and len(classes) > 1:
                        class_index = 1 if len(classes) == 2 else prediction
                        explained = label_encoder.inverse_transform([class_index])[0] \
                            if label_encoder else classes[class_index]

                    shap_vals, shap_feats, expected = compute_shap_single(
                        model, processed, preprocessor, class_index=class_index
                    )

                    # Keep top 15 by absolute contribution
                    order = np.argsort(np.abs(shap_vals))[::-1][:15]
                    vals  = shap_vals[order]
                    names = [shap_feats[i] for i in order]
                    # Show the input value for raw numeric features; one-hot
                    # features (e.g. "Contract_Month-to-month") already name it.
                    labels = [f"{n} = {input_data[n]}" if n in input_data else n for n in names]

                    colors = [theme.NEGATIVE if v > 0 else theme.BLUE for v in vals]

                    st.divider()
                    st.subheader("Why this prediction?")
                    target_txt = f"the chance of **{explained}**" if explained is not None else "the prediction"
                    st.caption(
                        f"Each bar shows how much that feature pushed {target_txt} up (red) "
                        "or down (blue) from the model's baseline. "
                        f"Baseline: {expected:.4f}."
                    )
                    fig_w = go.Figure(go.Bar(
                        x=vals[::-1],
                        y=labels[::-1],
                        orientation="h",
                        marker_color=colors[::-1],
                    ))
                    fig_w.add_vline(x=0, line_dash="dash", line_color=theme.MUTED)
                    fig_w.update_layout(
                        xaxis_title="SHAP contribution",
                        height=max(350, len(vals) * 28),
                    )
                    st.plotly_chart(fig_w, use_container_width=True, config={"scrollZoom": False})
                except Exception:
                    pass  # SHAP is optional — never block the prediction result

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # ── Batch prediction ──────────────────────────────────────────────────────
    with tab2:
        st.subheader("Upload a CSV for batch predictions")
        st.caption("The file should have the same feature columns as the training data (target column is optional).")

        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="batch_upload")

        if uploaded:
            df = pd.read_csv(uploaded)
            st.write(f"Loaded **{len(df):,} rows**")
            st.dataframe(df.head(5), use_container_width=True)

            if st.button("Run Batch Predictions", type="primary"):
                try:
                    # Get the exact feature columns the preprocessor was trained on
                    num_features = list(preprocessor.transformers_[0][2])
                    cat_features = list(preprocessor.transformers_[1][2])
                    expected_features = num_features + cat_features

                    df_clean = clean_raw_data(df.copy())

                    # Fill any features the model needs but the file doesn't have
                    missing_cols = set(expected_features) - set(df_clean.columns)
                    if missing_cols:
                        for col in missing_cols:
                            df_clean[col] = 0.0 if col in num_features else "unknown"
                        st.warning(
                            f"These columns were missing from your file and filled with defaults: "
                            f"{sorted(missing_cols)}. Results may be less accurate."
                        )

                    X = df_clean[expected_features]
                    processed = preprocessor.transform(X)
                    predictions = model.predict(processed)

                    results = df.copy()
                    results["predicted"] = predictions
                    st.session_state["pipe_predicted"] = True

                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(processed)
                        if proba.shape[1] == 2:
                            results["probability"] = proba[:, 1].round(4)
                        if label_encoder is not None:
                            results["label"] = label_encoder.inverse_transform(predictions)
                        else:
                            results["label"] = pd.Series(predictions).map({1: "Yes", 0: "No"}).values
                        pos_count = int((predictions == 1).sum())
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Total Records", f"{len(results):,}")
                        c2.metric("Predicted Positive", f"{pos_count:,}")
                        c3.metric("Positive Rate", f"{pos_count / len(results) * 100:.1f}%")
                    else:
                        st.metric("Total Records", f"{len(results):,}")

                    st.dataframe(results.head(20), use_container_width=True)

                    # Download button
                    csv_buffer = io.StringIO()
                    results.to_csv(csv_buffer, index=False)
                    st.download_button(
                        "Download Predictions CSV",
                        data=csv_buffer.getvalue(),
                        file_name="predictions.csv",
                        mime="text/csv",
                    )

                except Exception as e:
                    st.error(f"Batch prediction failed: {e}")
