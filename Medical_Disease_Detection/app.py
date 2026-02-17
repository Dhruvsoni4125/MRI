import streamlit as st
import os
from PIL import Image
import numpy as np

# Suppress TensorFlow oneDNN logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input

# Load the trained model
@st.cache_resource
def load_prediction_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'models', 'mri_model_trained.keras')
    if not os.path.exists(model_path):
        st.error(f"Model file not found at: {model_path}")
        st.stop()
    return load_model(model_path)

model = load_prediction_model()
class_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']

def main():
    # Page Configuration
    st.set_page_config(page_title="Medical Disease Detection", layout="wide")
    
    st.title("Medical Disease Detection System")
    st.markdown("Use the sidebar to navigate and upload an image for analysis.")

    # Sidebar for Navigation
    st.sidebar.title("Options")
    app_mode = st.sidebar.selectbox("Choose Mode", ["Home", "Disease Detection", "About"])

    if app_mode == "Home":
        st.subheader("Welcome")
        st.write("This application uses Artificial Intelligence to detect diseases from medical imaging.")
        st.info("Navigate to the **Disease Detection** page to start.")

    elif app_mode == "Disease Detection":
        st.header("Upload Medical Image")
        
        # File Uploader
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
        
        if uploaded_file is not None:
            # Display the uploaded image
            st.image(uploaded_file, caption="Uploaded Image", width=300)
            
            # Predict Button
            if st.button("Predict"):
                with st.spinner("Analyzing..."):
                    image = Image.open(uploaded_file).convert('RGB')
                    
                    # Preprocessing
                    IMAGE_SIZE = 128
                    img = image.resize((IMAGE_SIZE, IMAGE_SIZE))
                    img_array = img_to_array(img) / 255.0
                    img_array = np.expand_dims(img_array, axis=0)

                    # Prediction
                    predictions = model.predict(img_array)
                    predicted_class_index = np.argmax(predictions, axis=1)[0]
                    confidence_score = np.max(predictions, axis=1)[0]
                    result = class_labels[predicted_class_index]

                    st.success("Analysis Complete!")
                    
                    if result == 'notumor':
                        st.write("### Prediction: **No Tumor Detected**")
                    else:
                        st.write(f"### Prediction: **Tumor Detected: {result}**")
                        
                    st.write(f"Confidence: **{confidence_score*100:.2f}%**")
                    st.progress(int(confidence_score * 100))

    elif app_mode == "About":
        st.subheader("About")
        st.write("Medical Disease Detection Project.")

if __name__ == "__main__":
    main()