"""Streamlit dashboard for the trained educational PneumoniaMNIST model."""
import json
from pathlib import Path
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from dataset import RESULTS_DIR, CLASS_NAMES, MedMNISTDataset
from predict import load_model, predict_image
from gradcam import make_gradcam

ROOT=Path(__file__).parent
st.set_page_config(page_title="Pneumonia X-ray Research Demo",page_icon="🩻",layout="wide")
st.markdown("""<style>
.stApp {background:#f5f8fb;color:#142b45} h1,h2,h3 {color:#142b45} .stButton>button {background:#087f83;color:white;border-radius:5px;border:0}
.metric-card {background:white;border:1px solid #dce5ec;border-left:4px solid #087f83;padding:1rem;border-radius:6px}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def get_model(): return load_model()

def disclaimer(): st.warning("Educational research prototype trained on low-resolution pediatric chest X-rays. It is not a clinically validated diagnostic tool. Displayed model scores are not medically calibrated probabilities.")

def metrics_data():
    path=RESULTS_DIR/"metrics.json"
    if not path.exists(): return None
    return json.loads(path.read_text(encoding="utf-8"))

st.sidebar.title("Pneumonia Detection")
page=st.sidebar.radio("Navigate",["Home","Pneumonia Detection","Model Performance","Sample Predictions","About"])
st.sidebar.caption("Research prototype · MedMNIST PneumoniaMNIST")
if page=="Home":
    st.title("Pneumonia Detection from Chest X-rays")
    st.write("A compact CNN classifies low-resolution grayscale chest X-rays as Normal or Pneumonia. Grad-CAM provides a visual view of image regions that influenced a prediction.")
    disclaimer()
    m=metrics_data()
    if m:
        cols=st.columns(4)
        for c,(label,key) in zip(cols,[("Accuracy","accuracy"),("Precision","precision"),("Recall","recall_sensitivity"),("F1 score","f1")]): c.metric(label,f"{m[key]:.1%}")
    else: st.info("No evaluation metrics found. Run python evaluate.py after training.")
    a,b=st.columns(2); a.subheader("CNN architecture"); a.write("28×28 grayscale → Conv/BN/ReLU/MaxPool (32, 64, 128) → adaptive average pooling → dropout → 2 logits")
    b.subheader("Dataset"); b.write("PneumoniaMNIST official splits: 4,708 training, 524 validation and 624 test images.")
    for file in ["dataset_samples.png","class_distribution.png"]:
        if (RESULTS_DIR/file).exists(): st.image(str(RESULTS_DIR/file),caption=file.replace("_"," "))
elif page=="Pneumonia Detection":
    st.title("Analyze an X-ray image"); disclaimer()
    uploaded=st.file_uploader("Upload PNG, JPG or JPEG",type=["png","jpg","jpeg"])
    if uploaded:
        try:
            image=Image.open(uploaded).convert("L"); st.image(image,caption="Uploaded image",width=300)
            if st.button("Analyze image",type="primary"):
                model,device=get_model(); result=predict_image(model,image,device); cam=make_gradcam(model,result["tensor"],result["class_index"],device)
                st.subheader(f"Predicted class: {result['class']}")
                st.caption(f"Model score (not medically calibrated): {max(result['probabilities']):.1%}")
                st.bar_chart({CLASS_NAMES[i]:float(result["probabilities"][i]) for i in range(2)})
                left,right=st.columns(2); left.image(image.resize((28,28)),caption="Preprocessed X-ray",width=250)
                fig,ax=plt.subplots(); ax.imshow(image.convert("L").resize((28,28)),cmap="gray"); ax.imshow(cam,cmap="jet",alpha=.45); ax.axis("off"); right.pyplot(fig); plt.close(fig); right.caption("Grad-CAM overlay")
        except FileNotFoundError as e: st.error(str(e))
        except (UnidentifiedImageError,OSError,ValueError) as e: st.error(f"Could not read this image. Upload a valid PNG or JPEG. Details: {e}")
    elif not (ROOT/"models"/"best_model.pth").exists(): st.info("Train a model with python train.py before analyzing images.")
elif page=="Model Performance":
    st.title("Independent test performance"); disclaimer(); m=metrics_data()
    if m:
        cols=st.columns(4)
        for c,(label,key) in zip(cols,[("Accuracy","accuracy"),("Precision","precision"),("Recall","recall_sensitivity"),("F1 score","f1")]): c.metric(label,f"{m[key]:.1%}")
        for file in ["confusion_matrix.png","roc_curve.png","accuracy_curve.png","loss_curve.png"]:
            if (RESULTS_DIR/file).exists(): st.image(str(RESULTS_DIR/file),caption=file.replace("_"," "))
        report=RESULTS_DIR/"classification_report.txt"
        if report.exists(): st.code(report.read_text(encoding="utf-8"))
        st.json({k:v for k,v in m.items() if k not in ["confusion_matrix","class_counts"]})
    else: st.info("Evaluation results are not available. Run python evaluate.py after training.")
elif page=="Sample Predictions":
    st.title("Held-out test samples"); disclaimer()
    try:
        ds=MedMNISTDataset("test",augment=False); model,device=get_model(); idx=st.number_input("Test sample index",0,len(ds)-1,0)
        img,label=ds.base[int(idx)]; image=Image.fromarray(np.asarray(img).squeeze()).convert("L"); result=predict_image(model,image,device)
        a,b=st.columns(2); a.image(image,caption=f"Actual: {CLASS_NAMES[int(np.asarray(label).reshape(-1)[0])]} "); b.image(image,caption=f"Predicted: {result['class']} · score {max(result['probabilities']):.1%}")
    except Exception as e: st.error(f"Could not load test data/model: {e}")
    if (RESULTS_DIR/"sample_predictions.png").exists(): st.image(str(RESULTS_DIR/"sample_predictions.png"),caption="Correct and incorrect held-out predictions")
elif page=="About":
    st.title("About this project"); disclaimer()
    st.markdown("""
**Method.** The official MedMNIST train, validation and test splits are used. Training images receive light random horizontal flip/rotation augmentation. The CNN uses three convolutional blocks (32, 64, 128 channels), batch normalization, ReLU and max pooling, then adaptive average pooling, dropout and a two-class output. Adam (0.001), cross-entropy and early stopping select the best validation-loss checkpoint.

**Technologies:** Python, PyTorch, MedMNIST, scikit-learn, Matplotlib and Streamlit. **Dataset:** [PneumoniaMNIST](https://medmnist.com/), 28×28 grayscale pediatric chest X-rays derived from a public pediatric dataset.

**Limitations:** Tiny 28×28 images, pediatric-only source cohort, class and source biases, limited sample size, and no clinical validation. Grad-CAM is an approximate attribution visualization and must not guide care. Future work could assess external cohorts, higher-resolution data, calibration, subgroup performance and prospective clinical validation.
""")
