import io
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Cell Nuclei Segmentation (U-Net)", layout="wide")

MODEL_PATH = "cell_nuclei_seg_u-net_model_final.h5"
IMG_H, IMG_W, IMG_C = 128, 128, 3

def build_unet():
    inputs = tf.keras.layers.Input((IMG_H, IMG_W, IMG_C))
    s = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    c1 = tf.keras.layers.Conv2D(16, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(s)
    c1 = tf.keras.layers.Dropout(0.1)(c1)
    c1 = tf.keras.layers.Conv2D(16, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c1)
    p1 = tf.keras.layers.MaxPooling2D((2, 2))(c1)

    c2 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(p1)
    c2 = tf.keras.layers.Dropout(0.1)(c2)
    c2 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c2)
    p2 = tf.keras.layers.MaxPooling2D((2, 2))(c2)

    c3 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(p2)
    c3 = tf.keras.layers.Dropout(0.2)(c3)
    c3 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c3)
    p3 = tf.keras.layers.MaxPooling2D((2, 2))(c3)

    c4 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(p3)
    c4 = tf.keras.layers.Dropout(0.2)(c4)
    c4 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c4)
    p4 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(c4)

    c5 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(p4)
    c5 = tf.keras.layers.Dropout(0.3)(c5)
    c5 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c5)

    u6 = tf.keras.layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding="same")(c5)
    u6 = tf.keras.layers.concatenate([u6, c4])
    c6 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(u6)
    c6 = tf.keras.layers.Dropout(0.2)(c6)
    c6 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c6)

    u7 = tf.keras.layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding="same")(c6)
    u7 = tf.keras.layers.concatenate([u7, c3])
    c7 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(u7)
    c7 = tf.keras.layers.Dropout(0.2)(c7)
    c7 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c7)

    u8 = tf.keras.layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding="same")(c7)
    u8 = tf.keras.layers.concatenate([u8, c2])
    c8 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(u8)
    c8 = tf.keras.layers.Dropout(0.1)(c8)
    c8 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c8)

    u9 = tf.keras.layers.Conv2DTranspose(16, (2, 2), strides=(2, 2), padding="same")(c8)
    u9 = tf.keras.layers.concatenate([u9, c1], axis=3)
    c9 = tf.keras.layers.Conv2D(16, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(u9)
    c9 = tf.keras.layers.Dropout(0.1)(c9)
    c9 = tf.keras.layers.Conv2D(16, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(c9)

    outputs = tf.keras.layers.Conv2D(1, (1, 1), activation="sigmoid")(c9)
    return tf.keras.Model(inputs=[inputs], outputs=[outputs])

@st.cache_resource
def load_unet_model():
    model = build_unet()
    model.load_weights(MODEL_PATH)
    return model

st.title("Cell Nuclei Segmentation (U-Net)")
st.write("Upload a microscopy image to predict cell nuclei masks using the trained U-Net model.")

model = load_unet_model()

threshold = st.sidebar.slider("Probability Threshold", 0.1, 0.9, 0.5, 0.05)
uploaded_file = st.file_uploader("Upload Microscopy Image", type=["png", "jpg", "jpeg", "tif", "tiff"])

if uploaded_file is not None:
    input_img = Image.open(uploaded_file).convert("RGB")
    orig_w, orig_h = input_img.size
    orig_arr = np.array(input_img)

    # Keep 0-255 range because Rescaling(1.0 / 255.0) is inside the model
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

    buf = io.BytesIO()
    mask_pil.save(buf, format="PNG")
    st.download_button(
        label="Download Predicted Mask (PNG)",
        data=buf.getvalue(),
        file_name="predicted_mask.png",
        mime="image/png",
    )
