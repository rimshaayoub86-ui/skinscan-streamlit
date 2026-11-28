"""SkinScan AI - Streamlit version.
Photo -> U-Net segmentation -> lesion crop -> EfficientNet-B2 classification -> Grad-CAM.
Models ml.py ke andar load hote hain (models/ folder se)."""
import hashlib
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="SkinScan AI", page_icon="🔬", layout="wide")

DISCLAIMER = "Educational tool only. Not a medical diagnosis. Please consult a qualified dermatologist."

# code: (rang, tag, explanation)
CLASS_INFO = {
    "akiec": (":orange", "Pre-cancerous", "Rough, scaly patches caused by long-term sun damage. Some can turn into skin cancer if left untreated."),
    "bcc":   (":red", "Cancerous", "The most common type of skin cancer. It grows slowly and rarely spreads, but it needs medical treatment."),
    "bkl":   (":green", "Benign", "Non-cancerous growths such as sun spots or seborrheic keratoses. Usually harmless."),
    "df":    (":green", "Benign", "A small, firm and harmless skin bump, most often found on the legs."),
    "mel":   (":red", "Cancerous", "A serious type of skin cancer. Early detection greatly improves treatment results."),
    "nv":    (":green", "Benign", "Common moles. Most are harmless, but any change in size, shape or colour should be checked."),
    "vasc":  (":green", "Benign", "Lesions of small blood vessels such as cherry angiomas. Usually harmless."),
}

RISK = {
    "low":      ("Low attention", "The result points mostly to harmless lesion types. Keep an eye on it and re-check if it changes."),
    "moderate": ("Moderate attention", "There is some chance of a concerning type. Showing it to a dermatologist is a good idea."),
    "high":     ("High attention", "There is a higher chance of a concerning type. Please consult a dermatologist soon."),
}

# Asli test results (1,511 images)
PERF = pd.DataFrame(
    [
        ["Actinic keratoses", 0.610, 0.581, 0.595, 43],
        ["Basal cell carcinoma", 0.830, 0.785, 0.807, 93],
        ["Benign keratosis", 0.759, 0.783, 0.771, 217],
        ["Dermatofibroma", 0.780, 0.727, 0.753, 44],
        ["Melanoma", 0.578, 0.649, 0.612, 171],
        ["Melanocytic nevi", 0.926, 0.907, 0.917, 908],
        ["Vascular lesion", 0.914, 0.914, 0.914, 35],
    ],
    columns=["Class", "Precision", "Recall", "F1", "Support"],
)


@st.cache_resource(show_spinner="Loading models... the first start can take a minute.")
def load_engine():
    import ml  # models yahin load hote hain, sirf ek baar
    return ml


@st.cache_data(show_spinner=False, max_entries=3)
def run_analysis(data: bytes):
    ml = load_engine()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1280, 1280))          # bari photos se memory bachane ke liye
    arr = np.array(img)
    r = ml.analyze(arr)
    r["orig"] = arr
    return r


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("SkinScan AI")
    st.write(
        "A U-Net (ResNet34) finds the lesion, then an EfficientNet-B2 classifier "
        "predicts one of 7 HAM10000 classes. Grad-CAM shows where the model looked."
    )
    with st.expander("Model performance"):
        st.caption("Classifier, 1,511 test images")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", "0.839")
        c2.metric("Balanced acc.", "0.764")
        st.metric("Macro F1", "0.767")
        st.caption("U-Net, validation set")
        c3, c4 = st.columns(2)
        c3.metric("Dice", "0.944")
        c4.metric("IoU", "0.903")
        st.dataframe(PERF, hide_index=True)
        st.caption("Melanoma recall is only about 65%, so a low-risk result is never a clearance.")

# ---------------------------------------------------------------- main
st.title("SkinScan AI")
st.caption("Upload a clear, close-up photo of the skin lesion to analyze it.")

file = st.file_uploader("Photo of the lesion (JPG or PNG)", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Tips: good lighting, lesion in the centre, close-up and in focus.")
    st.stop()

data = file.getvalue()
key = hashlib.md5(data).hexdigest()

st.image(data, caption="Selected image", width=320)
if st.button("Analyze", type="primary"):
    st.session_state["done"] = key
if st.session_state.get("done") != key:
    st.stop()

with st.spinner("Analyzing: segmenting the lesion, classifying it and generating the heatmap..."):
    try:
        r = run_analysis(data)
    except Exception as e:
        st.error(f"Could not analyze this image: {e}")
        st.stop()

color, tag, text = CLASS_INFO[r["class_code"]]
risk_label, risk_text = RISK[r["risk"]["level"]]
pct = r["confidence"] * 100

st.divider()
left, right = st.columns([4, 1])
with left:
    st.markdown(f"{color}[**{tag}**]")
    st.header(r["prediction"])
    st.write(text)
with right:
    st.metric("Confidence", f"{pct:.0f}%")

msg = (
    f"**{risk_label}** · {r['risk']['score'] * 100:.0f}% combined chance of "
    f"Melanoma, BCC or Actinic Keratoses\n\n{risk_text}"
)
if r["confidence"] < 0.6:
    msg += "\n\nModel confidence is low for this image, so please treat the result carefully."
{"low": st.success, "moderate": st.warning, "high": st.error}[r["risk"]["level"]](msg)

st.subheader("Image analysis")
strength = st.slider("Segmentation overlay strength", 0, 100, 100) / 100
orig = r["orig"]
mixed = (orig * (1 - strength) + r["overlay"] * strength).astype(np.uint8)

cols = st.columns(3 if r.get("cam") is not None else 2)
cols[0].image(orig, caption="Original")
cols[1].image(mixed, caption="Segmentation (U-Net lesion boundary)")
if r.get("cam") is not None:
    cols[2].image(r["cam"], caption="Grad-CAM on the lesion crop (red = model focus)")
st.caption(f"Lesion area: {r['lesion_area_percent']:.1f}% of the image")

st.subheader("Class probabilities")
for name, v in sorted(r["probabilities"].items(), key=lambda kv: -kv[1]):
    st.progress(float(v), text=f"{name} · {v * 100:.1f}%")

st.warning(DISCLAIMER, icon="⚠️")
st.caption("SkinScan AI · Final Year Project · Educational tool only, not a medical diagnosis.")
