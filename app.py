import io
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Cell Nuclei Segmentation (U-Net)", layout="wide")

MODEL_PATH = "cell_nuclei_seg_u-net_model_final.h5"
IMG_H, IMG_W = 128, 128

@st.cache_resource
def load_unet_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)

st.title("Cell Nuclei Segmentation (U-Net)")
st.write("Upload a microscopy image to predict cell nuclei masks using the trained U-Net model.")

model = load_unet_model()

threshold = st.sidebar.slider("Probability Threshold", 0.1, 0.9, 0.5, 0.05)
uploaded_file = st.file_uploader("Upload Microscopy Image", type=["png", "jpg", "jpeg", "tif", "tiff"])

if uploaded_file is not None:
    input_img = Image.open(uploaded_file).convert("RGB")
    orig_w, orig_h = input_img.size
    orig_arr = np.array(input_img)

    # Keep 0-255 range because the model has Lambda(lambda x: x / 255.0) inside
    resized = np.array(input_img.resize((IMG_W, IMG_H)), dtype=np.float32)
    batch = np.expand_dims(resized, axis=0)

    with st.spinner("Running segmentation..."):
        pred = model.predict(batch, verbose=0)[0, :, :, 0]

    binary_small = (pred > threshold).astype(np.uint8) * 255
    mask_pil = Image.fromarray(binary_small).resize((orig_w, orig_h), Image.NEAREST)
    mask_arr = np.array(mask_pil)

    overlay = orig_arr.copy()
    mask_bool = mask_arr > 127
    overlay[mask_bool] = (
        0.55 * overlay[mask_bool] + 0.45 * np.array([0, 255, 180])
    ).astype(np.uint8)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Original Image")
        st.image(input_img, use_container_width=True)
    with col2:
        st.subheader("Predicted Mask")
        st.image(mask_pil, use_container_width=True)
    with col3:
        st.subheader("Overlay")
        st.image(overlay, use_container_width=True)

    # Optional download button for the predicted mask
    buf = io.BytesIO()
    mask_pil.save(buf, format="PNG")
    st.download_button(
        label="Download Predicted Mask (PNG)",
        data=buf.getvalue(),
        file_name="predicted_mask.png",
        mime="image/png",
    )
