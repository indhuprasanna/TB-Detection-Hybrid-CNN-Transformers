import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

model = tf.keras.models.load_model(
    "tb_detection_model.h5",
    compile=False
)

st.title("Tuberculosis Detection Using Chest X-Rays")

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        image,
        caption="Uploaded X-Ray"
    )

    image = cv2.resize(
        image,
        (128,128)
    )

    image = image/255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    prediction = model.predict(image)[0][0]

    if prediction > 0.5:

        st.error(
            f"TB Present ({prediction*100:.2f}%)"
        )

    else:

        st.success(
            f"TB Not Present ({(1-prediction)*100:.2f}%)"
        )