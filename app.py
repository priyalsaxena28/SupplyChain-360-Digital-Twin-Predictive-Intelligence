import streamlit as st
import pandas as pd
import joblib
import base64
from pathlib import Path

st.set_page_config(
    page_title="SupplyChain 360",
    page_icon="📦",
    layout="wide"
)

st.title("📦 SupplyChain 360")
st.subheader("Late Delivery Risk Prediction")
st.write("Upload an order data CSV file to predict late delivery risk.")

# Load saved model
@st.cache_resource
def load_model():
    path = Path(__file__).parent / "late_delivery_rf_bundle.joblib"
    return joblib.load(path)

try:
    bundle = load_model()
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    feature_columns = bundle["feature_columns"]
    st.success("Prediction model loaded successfully!")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# CSV upload
uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in feature_columns if col not in data.columns
        ]

        if missing_columns:
            st.error("Missing required columns:")
            st.write(missing_columns)
            st.stop()

        input_data = data[feature_columns].copy()

        # Generate predictions
        if hasattr(model, "named_steps"):
            predictions = model.predict(input_data)
            probabilities = model.predict_proba(input_data)[:, 1]
        else:
            transformed_data = preprocessor.transform(input_data)
            predictions = model.predict(transformed_data)
            probabilities = model.predict_proba(transformed_data)[:, 1]

        results = data.copy()
        results["Predicted_Late_Delivery_Risk"] = [
            "High Risk" if prediction == 1 else "Low Risk"
            for prediction in predictions
        ]
        results["Late_Delivery_Risk_Probability"] = probabilities.round(4)

        st.success("Predictions generated successfully!")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Orders", len(results))
        col2.metric("High Risk Orders", int((predictions == 1).sum()))
        col3.metric("Low Risk Orders", int((predictions == 0).sum()))

        st.subheader("Prediction Results")
        st.dataframe(results, use_container_width=True)

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Predictions",
            data=csv,
            file_name="late_delivery_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
st.divider()

st.header("📊 SupplyChain 360 – Power BI Dashboard")

st.write("Explore the complete six-page supply chain analytics report.")

with open("dashboards.pdf", "rb") as pdf_file:
    pdf_bytes = pdf_file.read()

st.download_button(
    label="📥 Download Power BI Dashboard",
    data=pdf_bytes,
    file_name="SupplyChain_360_Dashboard.pdf",
    mime="application/pdf"
)

import base64

pdf_base64 = base64.b64encode(pdf_bytes).decode("utf-8")

st.markdown(
    f'<iframe src="data:application/pdf;base64,{pdf_base64}" '
    'width="100%" height="800" type="application/pdf"></iframe>',
    unsafe_allow_html=True
)
