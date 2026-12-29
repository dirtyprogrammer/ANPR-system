import streamlit as st
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

# ---------- App configuration ----------
st.set_page_config(
    page_title="Intelligent Vehicle Monitoring",
    page_icon="🚘",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.onnx"
INPUT_SIZE = 416

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp { background-color: #0b1220; color: #e5edf5; }
    [data-testid="stSidebar"] { background-color: #111c2d; }
    .main-title { font-size: 2rem; font-weight: 750; color: #f3f7fb; }
    .sub-title { color: #9fb0c3; margin-bottom: 1.2rem; }
    .metric-card {
        background: #152338; border: 1px solid #263b55;
        border-radius: 12px; padding: 18px 20px;
    }
    .metric-label { color: #9fb0c3; font-size: .9rem; }
    .metric-value { color: #f3f7fb; font-size: 1.8rem; font-weight: 700; }
    .panel {
        background: #111e30; border: 1px solid #263b55;
        border-radius: 12px; padding: 18px;
    }
</style>
""", unsafe_allow_html=True)


# ---------- Model loading and inference ----------
@st.cache_resource
def load_plate_model(model_path):
    """Load the ONNX model once and reuse the CPU inference session."""
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"]
    )


def prepare_image(image_rgb):
    """
    Resize with aspect ratio preserved and pad to 416x416.
    Returns the model tensor and letterbox metadata for box rescaling.
    """
    original_h, original_w = image_rgb.shape[:2]
    scale = min(INPUT_SIZE / original_w, INPUT_SIZE / original_h)

    resized_w = int(round(original_w * scale))
    resized_h = int(round(original_h * scale))
    resized = cv2.resize(
        image_rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
    )

    pad_w = INPUT_SIZE - resized_w
    pad_h = INPUT_SIZE - resized_h
    left = int(round(pad_w / 2 - 0.1))
    right = int(round(pad_w / 2 + 0.1))
    top = int(round(pad_h / 2 - 0.1))
    bottom = int(round(pad_h / 2 + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    tensor = padded.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)

    return tensor, scale, left, top, original_w, original_h


def detect_plates(image_rgb, confidence_threshold=0.25):
    """Run ONNX inference and return an annotated RGB image and detections."""
    session = load_plate_model(MODEL_PATH)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    tensor, scale, pad_left, pad_top, original_w, original_h = prepare_image(image_rgb)
    prediction = session.run([output_name], {input_name: tensor})[0]
    prediction = np.asarray(prediction)

    # Exported model with NMS enabled is expected to return [1, 300, 6]:
    # x1, y1, x2, y2, confidence, class_id.
    prediction = np.squeeze(prediction, axis=0)
    if prediction.ndim != 2 or prediction.shape[1] < 6:
        raise ValueError(
            f"Unexpected model output shape: {prediction.shape}. "
            "Expected detections with 6 values per row."
        )

    annotated = image_rgb.copy()
    detections = []

    for row in prediction:
        x1, y1, x2, y2, score, class_id = [float(v) for v in row[:6]]

        if not np.isfinite([x1, y1, x2, y2, score, class_id]).all():
            continue
        if score < confidence_threshold or int(round(class_id)) != 0:
            continue

        # Undo letterbox padding and resize.
        x1 = (x1 - pad_left) / scale
        x2 = (x2 - pad_left) / scale
        y1 = (y1 - pad_top) / scale
        y2 = (y2 - pad_top) / scale

        x1 = int(np.clip(round(x1), 0, original_w - 1))
        x2 = int(np.clip(round(x2), 0, original_w - 1))
        y1 = int(np.clip(round(y1), 0, original_h - 1))
        y2 = int(np.clip(round(y2), 0, original_h - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "Plate": len(detections) + 1,
            "Confidence": round(score, 3),
            "Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})"
        })

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 120), 3)
        label = f"Plate {score:.2f}"
        text_y = max(y1 - 10, 25)
        cv2.putText(
            annotated, label, (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 120), 2,
            cv2.LINE_AA
        )

    return annotated, detections


def metric(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ---------- Session state ----------
if "detections" not in st.session_state:
    st.session_state.detections = []
if "images_processed" not in st.session_state:
    st.session_state.images_processed = 0


# ---------- Navigation ----------
st.sidebar.title("🚘 Vehicle Monitor")
st.sidebar.caption("Intelligent Number Plate Detection")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Image Detection", "Video Detection", "Webcam Detection", "Detection History"],
)
st.sidebar.divider()
st.sidebar.caption("Prototype • Local application")


# ---------- Pages ----------
if page == "Dashboard":
    st.markdown('<div class="main-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Overview of the number plate monitoring system</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        metric("Total detections", len(st.session_state.detections))
    with c2:
        metric("Images processed", st.session_state.images_processed)
    with c3:
        metric("System status", "Ready" if MODEL_PATH.exists() else "Model missing")

    st.write("")
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown(
            '<div class="panel"><h3>Getting started</h3>'
            '<p>Choose Image Detection to upload a vehicle image. '
            'Video and webcam detection will be connected in later steps.</p></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="panel"><h3>Planned modules</h3>'
            '<p>YOLOv8 plate detection<br>OCR text recognition<br>'
            'Detection history<br>Date, time and camera location</p></div>',
            unsafe_allow_html=True,
        )

elif page == "Image Detection":
    st.markdown('<div class="main-title">Image Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Upload a vehicle image to detect and highlight number plates.</div>',
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.info("Make sure best.onnx is inside the project's models folder.")
    else:
        uploaded = st.file_uploader(
            "Choose a vehicle image", type=["jpg", "jpeg", "png"], key="image_upload"
        )
        confidence = st.slider(
            "Detection confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Increase this value to reduce low-confidence detections."
        )

        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            image_rgb = np.array(image)

            preview_col, result_col = st.columns(2)
            with preview_col:
                st.subheader("Uploaded image")
                st.image(image_rgb, use_container_width=True)

            if st.button("Run number plate detection", type="primary"):
                try:
                    with st.spinner("Running number plate detection on CPU..."):
                        annotated, found = detect_plates(image_rgb, confidence)

                    st.session_state.images_processed += 1
                    for item in found:
                        st.session_state.detections.append({
                            "Date and time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Source": uploaded.name,
                            **item
                        })

                    with result_col:
                        st.subheader("Detection result")
                        st.image(annotated, use_container_width=True)

                    if found:
                        st.success(f"Detection complete: {len(found)} possible plate(s) found.")
                        st.dataframe(found, use_container_width=True)
                    else:
                        st.warning(
                            "No plates were detected at this confidence threshold. "
                            "Try a clearer, well-lit image or adjust the threshold."
                        )

                    st.caption(
                        "This is an experimental model trained on a small dataset. "
                        "Detections may be missed or incorrect; results are not guaranteed."
                    )

                except Exception as exc:
                    st.error(f"Detection failed: {exc}")
                    st.exception(exc)

elif page == "Video Detection":
    st.markdown('<div class="main-title">Video Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Upload a video for frame-by-frame processing.</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov"], key="video")
    if uploaded:
        st.video(uploaded)
        st.info("Video preview is available. Frame-by-frame plate detection will be added next.")

elif page == "Webcam Detection":
    st.markdown('<div class="main-title">Webcam Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Capture an image using your computer camera.</div>',
        unsafe_allow_html=True,
    )
    camera_photo = st.camera_input("Take a test photo with your webcam")
    if camera_photo is not None and MODEL_PATH.exists():
        if st.button("Detect plates in captured photo", type="primary"):
            try:
                camera_image = Image.open(camera_photo).convert("RGB")
                camera_rgb = np.array(camera_image)
                annotated, found = detect_plates(camera_rgb, 0.25)
                st.image(annotated, caption="Webcam detection result", use_container_width=True)
                if found:
                    st.success(f"{len(found)} possible plate(s) detected.")
                    st.dataframe(found, use_container_width=True)
                else:
                    st.warning("No plates detected in this captured image.")
            except Exception as exc:
                st.error(f"Detection failed: {exc}")
                st.exception(exc)
    elif not MODEL_PATH.exists():
        st.error("Model file not found in the models folder.")

elif page == "Detection History":
    st.markdown('<div class="main-title">Detection History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Detection records from this application session.</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.detections:
        st.dataframe(st.session_state.detections, use_container_width=True)
    else:
        st.info("No detection records yet. Run detection on an image first.")
