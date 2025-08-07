import streamlit as st
import numpy as np
import cv2
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model

st.title("Digit Classification")
model = load_model("digit_model.keras")

# Create a canvas for drawing
canvas_result = st_canvas(
    fill_color="#000000", 
    stroke_width=10,
    stroke_color="#FFFFFF",  # White ink
    background_color="#000000",  # Black canvas
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Predict"):
    if canvas_result.image_data is not None:
        img = canvas_result.image_data
        if np.all(img == 0):
            st.warning("Please draw a digit before predicting.")
        else:
            # Continue processing...
            img = cv2.cvtColor(img.astype("uint8"), cv2.COLOR_RGBA2GRAY)
            img = cv2.resize(img, (28, 28))
            img = img / 255.0
            img = img.reshape(1, 28 * 28)

            prediction = model.predict(img)
            result = np.argmax(prediction)
            st.success(f"🎯 Predicted Digit: **{result}**")

