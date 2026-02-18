import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import google.generativeai as genai

# 🔑 Gemini API Key
genai.configure(api_key="YOUR_REAL_API_KEY")

# 🤖 Load Gemini model
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

# 🧠 Load CNN model
model = tf.keras.models.load_model("pneumonia_model.h5")

IMG_SIZE = 224

st.title("🩺 Pneumonia Detection App")
st.write("Upload a Chest X-ray Image")

uploaded_file = st.file_uploader("Choose an X-ray image", type=["jpg", "png", "jpeg"])

# ---------------- PREDICTION BLOCK ---------------- ⭐
if uploaded_file is not None:

    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded X-ray", use_column_width=True)

    # Preprocess image
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # CNN Prediction
    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        label = "Pneumonia"
        confidence = float(prediction)
        st.error(f"🩺 Prediction: {label}")
    else:
        label = "Normal"
        confidence = float(1 - prediction)
        st.success(f"✅ Prediction: {label}")

    st.write(f"Confidence: {confidence:.2f}")

    # ---------------- GEMINI EXPLANATION BLOCK ---------------- ⭐
    prompt = f"""
    Prediction: {label}
    Confidence: {confidence:.2f}

    Provide a simple and patient-friendly explanation.
    Mention this is NOT a medical diagnosis.
    Advise consulting a qualified doctor.
    """

    response = gemini_model.generate_content(prompt)

    st.subheader("🤖 AI Explanation")
    st.write(response.text)

# ---------------- DISCLAIMER ---------------- ⭐
st.warning("⚠ This tool is for educational purposes only. Not a medical diagnosis.")
