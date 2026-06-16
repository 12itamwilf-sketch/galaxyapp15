import streamlit as st
import pathlib
import platform
import os
import requests
import fastai.vision.all as fastai
from fastai.vision.all import load_learner

# תיקון נתיבים ללינוקס
if platform.system() == 'Linux':
    pathlib.WindowsPath = pathlib.PosixPath

MODEL_FILENAME = "fastai_classification_model_galaxies_dan_v4.7.pkl"
MODEL_URL = f"https://huggingface.co/itamar123454/galaxy1234/resolve/main/{MODEL_FILENAME}"

st.title("Galaxy Morphological Classifier")

@st.cache_resource
def get_model():
    # הורדה
    if not os.path.exists(MODEL_FILENAME):
        response = requests.get(MODEL_URL)
        with open(MODEL_FILENAME, "wb") as f:
            f.write(response.content)
    
    # טעינה בטוחה - אנחנו משתמשים ב-pickle ישירות כדי לעקוף בעיות גרסה
    import pickle
    with open(MODEL_FILENAME, 'rb') as f:
        # זה טוען את המודל בלי להסתמך על ה-Resolver של fastai שגורם לשגיאה
        return pickle.load(f)

try:
    with st.spinner("טוען מודל..."):
        model = get_model()
    
    st.success("המודל נטען!")
    
    # ממשק העלאה
    uploaded_file = st.file_uploader("בחר תמונה...", type=["jpg", "png"])
    if uploaded_file is not None:
        img = fastai.PILImage.create(uploaded_file)
        # חיזוי
        pred, pred_idx, probs = model.predict(img)
        st.write(f"### התוצאה: {pred}")
        st.write(f"בטחון: {probs[pred_idx]:.4f}")

except Exception as e:
    st.error(f"שגיאה: {e}")