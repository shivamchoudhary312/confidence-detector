import streamlit as st
import pickle
import numpy as np
import os
from feature_extraction import extract_features
from helpers import read_image
import cv2

st.set_page_config(page_title="Confidence Detection", page_icon="💪", layout="centered")

st.title("💪 Confidence Level Detection from Posture")
st.write("Upload an image or use your camera to analyze your body posture and predict confidence level.")

@st.cache_resource
def load_model():
    try:
        model_path = "model/confidence_model.pkl"
        if not os.path.exists(model_path):
            st.error(f"Model file not found at {model_path}. Please run the training script first.")
            st.stop()
        
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        return data["model"], data["scaler"], data["label_encoder"]
    except EOFError:
        st.error("The model file appears to be corrupted. Please retrain the model.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()


model, scaler, label_encoder = load_model()


option = st.radio("Choose Input Type:", ["📸 Use Camera", "🖼️ Upload Image"])

if option == "🖼️ Upload Image":
    uploaded_file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = read_image(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
elif option == "📸 Use Camera":
    camera_image = st.camera_input("Take a picture")
    if camera_image:
        image = read_image(camera_image)
        st.image(image, caption="Captured Image", use_container_width=True)
else:
    image = None

if st.button("🔍 Analyze Confidence") and image is not None:
    features = extract_features(image)
    if features is None:
        st.error("No person detected. Try again with a clearer image.")
    else:
        features = features.reshape(1, -1)
        prediction = model.predict(features)[0]
        # st.success(f"Predicted Confidence Level: **{prediction}**")

        # Optional: confidence probability
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(features).max()
            prob_percent = prob * 100 
            st.progress(prob)
            st.write(f"Confidence Score: {prob_percent:.2f}%")
else:
    st.info("Please upload or capture an image to analyze.")
