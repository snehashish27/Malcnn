import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

st.set_page_config(page_title="Malaria Detector", page_icon="🔬")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('malcnn.keras')

model = load_model()

st.sidebar.title("About the Project")
st.sidebar.info("This is a beginner MedTech project using a 4-layer CNN to detect malaria parasites in blood smear images.")


st.title("🔬 Malaria Parasite Detection")
st.subheader("Reference for Upload")
col1, col2 = st.columns(2)

with col1:
    st.info("✅ **Correct: Single Cell**")
    # Tip: Host these images on your GitHub repo in a folder called 'assets'
    st.image("assets/correct_sample.png", caption="Cropped Single RBC", use_container_width=True)

with col2:
    st.warning("❌ **Incorrect: Wide View**")
    st.image("assets/incorrect_sample.jpg", caption="Full Blood Smear", use_container_width=True)

st.markdown("""
> **Note:** Please upload a **pre-cropped** image of a single red blood cell. 
> The model is optimized for 128x128 resolution focused on one cell.
""")
uploaded_file = st.file_uploader("Upload a cell image (JPG/PNG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Cell Image', use_container_width=True)
    img = image.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    with st.spinner('Analyzing cell...'):
        prediction = model.predict(img_array)[0][0]
    if prediction < 0.5:
        st.error(f"Prediction: **PARASITIZED** (Confidence: {(1-prediction)*100:.2f}%)")
    else:
        st.success(f"Prediction: **UNINFECTED** (Confidence: {prediction*100:.2f}%)")
