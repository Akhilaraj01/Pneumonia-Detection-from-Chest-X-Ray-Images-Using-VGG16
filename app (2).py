import os
import json
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Pneumonia Detection using VGG16",
    page_icon="🫁",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .sub-title {
        text-align: center;
        font-size: 18px;
        color: #7f8c8d;
        margin-bottom: 30px;
    }

    .result-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
        margin-top: 20px;
    }

    .normal-box {
        background-color: #e8f8f5;
        border: 2px solid #1abc9c;
    }

    .pneumonia-box {
        background-color: #fdecea;
        border: 2px solid #e74c3c;
    }

    .metric-card {
        padding: 18px;
        border-radius: 12px;
        background-color: #f7f9f9;
        text-align: center;
        border: 1px solid #dcdcdc;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "pneumonia_vgg16_model.keras"
CONFIG_PATH = "model_config.json"


# ============================================================
# LOAD CONFIG
# ============================================================

@st.cache_data
def load_config():

    if os.path.exists(CONFIG_PATH):

        with open(CONFIG_PATH, "r") as file:
            return json.load(file)

    return {}


config = load_config()


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_trained_model():

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    return model


try:

    model = load_trained_model()

except Exception as e:

    st.error(
        f"Error loading model: {e}"
    )

    st.stop()


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">🫁 Pneumonia Detection from Chest X-Ray</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Deep Learning based classification using VGG16 Transfer Learning'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Model Information")

    st.write(
        "**Architecture:** VGG16 Transfer Learning"
    )

    st.write(
        "**Input Size:** 224 × 224 × 3"
    )

    st.write(
        "**Classes:** NORMAL / PNEUMONIA"
    )

    st.write(
        "**Threshold:** 0.5"
    )

    st.divider()

    st.subheader("Test Performance")

    st.metric(
        "Accuracy",
        "89.26%"
    )

    st.metric(
        "Precision",
        "89.49%"
    )

    st.metric(
        "Recall",
        "93.85%"
    )

    st.metric(
        "F1-Score",
        "91.61%"
    )

    st.metric(
        "ROC-AUC",
        "0.9521"
    )

    st.divider()

    st.warning(
        "Educational use only. "
        "This system is not a substitute "
        "for professional medical diagnosis."
    )


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("Upload Chest X-Ray")

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_image(uploaded_image):

    img = uploaded_image.convert("RGB")

    resized_img = img.resize(
        (224, 224)
    )

    img_array = np.array(
        resized_img,
        dtype=np.float32
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )[0][0]

    if prediction >= 0.5:

        predicted_class = "PNEUMONIA"

        confidence = (
            prediction * 100
        )

    else:

        predicted_class = "NORMAL"

        confidence = (
            (1 - prediction) * 100
        )

    return (
        predicted_class,
        confidence,
        prediction
    )


# ============================================================
# DISPLAY UPLOADED IMAGE
# ============================================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    )

    col1, col2 = st.columns(
        [1, 1]
    )

    with col1:

        st.subheader(
            "X-Ray Preview"
        )

        st.image(
            image,
            caption="Uploaded Chest X-Ray",
            use_container_width=True
        )


    with col2:

        st.subheader(
            "AI Analysis"
        )

        st.write(
            "Click the button below to analyze the X-ray."
        )

        analyze_button = st.button(
            "🔍 Analyze X-Ray",
            use_container_width=True
        )

        if analyze_button:

            with st.spinner(
                "Analyzing chest X-ray..."
            ):

                predicted_class, confidence, raw_probability = predict_image(
                    image
                )

            st.success(
                "Analysis completed successfully."
            )


            # ====================================================
            # RESULT
            # ====================================================

            if predicted_class == "PNEUMONIA":

                st.markdown(
                    f"""
                    <div class="result-box pneumonia-box">

                    🫁 Prediction: PNEUMONIA

                    <br><br>

                    Confidence: {confidence:.2f}%

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="result-box normal-box">

                    ✅ Prediction: NORMAL

                    <br><br>

                    Confidence: {confidence:.2f}%

                    </div>
                    """,
                    unsafe_allow_html=True
                )


            st.progress(
                int(confidence)
            )


            st.write(
                f"**Prediction Confidence:** "
                f"{confidence:.2f}%"
            )


            # ====================================================
            # CLASS PROBABILITIES
            # ====================================================

            pneumonia_probability = (
                raw_probability * 100
            )

            normal_probability = (
                (1 - raw_probability) * 100
            )


            st.subheader(
                "Class Probabilities"
            )

            probability_col1, probability_col2 = st.columns(
                2
            )


            with probability_col1:

                st.metric(
                    "NORMAL Probability",
                    f"{normal_probability:.2f}%"
                )


            with probability_col2:

                st.metric(
                    "PNEUMONIA Probability",
                    f"{pneumonia_probability:.2f}%"
                )


            # ====================================================
            # INTERPRETATION
            # ====================================================

            st.subheader(
                "Interpretation"
            )


            if predicted_class == "PNEUMONIA":

                st.warning(
                    "The model detected image patterns "
                    "associated with the PNEUMONIA class."
                )

            else:

                st.info(
                    "The model classified this X-ray "
                    "as belonging to the NORMAL class."
                )


            st.error(
                "Important: This prediction is generated "
                "by an academic deep learning model and "
                "must not be used as a medical diagnosis."
            )


else:

    st.info(
        "👆 Upload a chest X-ray image to begin analysis."
    )


# ============================================================
# PROJECT INFORMATION
# ============================================================

st.divider()

st.subheader(
    "About the Project"
)

st.write(
    """
    This project uses the VGG16 convolutional neural network
    with transfer learning to classify chest X-ray images
    into NORMAL and PNEUMONIA categories.

    The model was trained using chest X-ray images and evaluated
    on an unseen test dataset. Data preprocessing, augmentation,
    class weighting, transfer learning, performance evaluation,
    ROC analysis, individual predictions and Grad-CAM
    explainability were included in the model development
    workflow.
    """
)


# ============================================================
# FINAL DISCLAIMER
# ============================================================

st.divider()

st.caption(
    "⚠️ Disclaimer: This application was developed for "
    "educational and academic purposes only. It is not "
    "intended for clinical use or medical decision making."
)