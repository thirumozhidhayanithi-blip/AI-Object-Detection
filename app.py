import streamlit as st
import onnxruntime as ort
from PIL import Image
import numpy as np
import cv2
import os
from collections import Counter

st.set_page_config(page_title="AI Object Detection", page_icon="📷", layout="wide")
st.title("📷 AI Object Detection")
st.write("Upload a photo or take a photo with your camera, AI will detect everything!")

NAMES = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]

@st.cache_resource
def load_model():
    return ort.InferenceSession("yolov8n.onnx", providers=["CPUExecutionProvider"])

model = load_model()

def detect(image):
    img = np.array(image)
    h, w = img.shape[:2]
    blob = cv2.resize(img, (640, 640)).astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[None]
    out = model.run(None, {model.get_inputs()[0].name: blob})[0][0].T
    boxes, scores, ids = [], [], []
    for row in out:
        cls = int(np.argmax(row[4:]))
        score = float(row[4 + cls])
        if score > 0.35:
            cx, cy, bw, bh = row[:4]
            x = int((cx - bw/2) * w / 640); y = int((cy - bh/2) * h / 640)
            boxes.append([x, y, int(bw * w / 640), int(bh * h / 640)])
            scores.append(score); ids.append(cls)
    keep = cv2.dnn.NMSBoxes(boxes, scores, 0.35, 0.45)
    result = img.copy(); found = []
    if len(keep) > 0:
        for i in keep.flatten():
            x, y, bw, bh = boxes[i]
            label = f"{NAMES[ids[i]]} {scores[i]*100:.0f}%"
            cv2.rectangle(result, (x, y), (x+bw, y+bh), (0, 255, 0), 3)
            cv2.putText(result, label, (x, max(y-10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            found.append((NAMES[ids[i]], scores[i]*100))
    return result, found

option = st.radio("How do you want to try?", ["📷 Camera", "🖼️ Upload Photo"], horizontal=True)
image = None
if option == "📷 Camera":
    photo = st.camera_input("Take a photo with your camera")
    if photo:
        image = Image.open(photo).convert("RGB")
else:
    uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")

if image is not None:
    with st.spinner("AI is looking... 👀"):
        annotated, found = detect(image)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Photo")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("AI Detected 🔥")
        st.image(annotated, use_container_width=True)

    st.subheader("📊 Count")
    if not found:
        st.warning("Nothing detected, please try another photo")
    else:
        counts = Counter(name for name, conf in found)
        cols = st.columns(len(counts) + 1)
        cols[0].metric("Total", len(found))
        for i, (name, count) in enumerate(counts.items()):
            cols[i+1].metric(name, count)

    st.subheader("What is in the photo?")
    for name, conf in found:
        st.success(f"✅ {name} - {conf:.1f}% confident")