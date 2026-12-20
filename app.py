import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# הגדרות עמוד בסיסיות
st.set_page_config(
    page_title="Fashion-MNIST Classifier",
    page_icon="👕",
    layout="centered",
    initial_sidebar_state="expanded"
)

# עיצוב פסטלי נקי (CSS)
st.markdown("""
    <style>
    /* רקע גרדיאנט פסטלי */
    .stApp {
        background: linear-gradient(135deg, #f3e5f5 0%, #e1f5fe 100%);
    }
    /* עיצוב הכרטיסייה המרכזית */
    .main .block-container {
        background-color: rgba(255, 255, 255, 0.94);
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 8px 24px rgba(103, 58, 183, 0.12);
        border: 2px solid #d1c4e9;
        margin-top: 1.5rem;
    }
    /* עיצוב סרגל הצד */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ede7f6 0%, #e3f2fd 100%);
        border-right: 2px solid #b39ddb;
    }
    [data-testid="stSidebar"] * {
        direction: ltr;
        text-align: left;
    }
    /* עיצוב כותרות */
    h1 {
        color: #4527a0;
        text-align: center;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    h2, h3 {
        color: #0277bd;
    }
    /* יישור לשמאל עבור אנגלית */
    .main p, .main div, .main label {
        direction: ltr;
        text-align: left;
    }
    /* עיצוב תיבת העלאת הקבצים */
    .stFileUploader {
        background-color: #f8f5fc;
        padding: 15px;
        border-radius: 15px;
        border: 2px dashed #9575cd;
    }
    </style>
""", unsafe_allow_html=True)

# סרגל צד עם הסבר פשוט וברור על המודל באנגלית
with st.sidebar:
    st.markdown("## 👕 About the Model")
    st.markdown("""
    This web application uses a **Convolutional Neural Network (CNN)** trained on the **Fashion-MNIST** dataset to classify clothing items into 10 categories:
    
- 👕 **T-shirt/top**
- 👖 **Trouser**
- 🧥 **Pullover**
- 👗 **Dress**
- 🧥 **Coat**
- 👡 **Sandal**
- 👔 **Shirt**
- 👟 **Sneaker**
- 👜 **Bag**
- 👢 **Ankle boot**
    """)
    st.divider()
    st.markdown("### ⚙️ How the Model Works")
    st.markdown("""
- **Image Size:** Every image is converted to grayscale and resized to 28×28 pixels.
- **Normalization:** Pixel values are scaled to the range [0, 1].
- **Scanning:** The CNN scans the image using convolutional and pooling layers to detect edges and shapes.
- **Final Answer:** It calculates the probability for each of the 10 items and picks the most likely one.
    """)
    st.divider()
    st.caption("⚠️ *Note: This model works best on centered clothing items with simple/dark backgrounds, similar to Fashion-MNIST.*")

# כותרת האתר באנגלית
st.title("AI Fashion Classifier 👕👟")
st.markdown(
    "<p style='text-align: center; color: #311b92; font-size: 18px;'>Upload an image of a clothing item (JPG / PNG) and the model will identify what it is.</p>",
    unsafe_allow_html=True
)
st.divider()

# הגדרות המודל והקישור לגוגל דרייב
MODEL_PATH = "fashion_mnist_model.keras"
FILE_ID = "YOUR_GOOGLE_DRIVE_FILE_ID_HERE"  # <--- החלף ב-ID של הקובץ שלך ב-Google Drive

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("👕 Loading the model for the first time... Please wait"):
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# שמות 10 הקטגוריות לפי סדר התוויות ב-Fashion-MNIST
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# כפתור להעלאת תמונה
uploaded_file = st.file_uploader("🛍️ Choose a clothing image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # הצגת התמונה המקורית שהועלתה
    image = Image.open(uploaded_file)
    st.image(image, caption="📸 Uploaded Image", use_container_width=True)
    
    # הכנת התמונה למודל (גווני אפור, גודל 28x28, נרמול ל-[0, 1] והוספת ערוץ)
    img_gray = image.convert("L")
    img_resized = img_gray.resize((28, 28))
    img_array = np.array(img_resized).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=-1)  # צורה: (28, 28, 1)
    img_array = np.expand_dims(img_array, axis=0)   # צורה: (1, 28, 28, 1)
    
    # חיזוי
    with st.spinner("🔍 Analyzing the item..."):
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_label = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100
    
    # הצגת התוצאה
    st.success(f"### ✅ Result: {predicted_label}")
    st.info(f"📊 **Model Confidence:** {confidence:.1f}%")
    
    # הצגת כל האחוזים בצורה מסודרת
    with st.expander("📋 Show probabilities for all items"):
        for i, name in enumerate(class_names):
            st.write(f"- {name}: **{predictions[0][i]*100:.1f}%**")
