import streamlit as st
from datetime import datetime
from pathlib import Path
import tempfile
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import pytesseract
# Tesseract OCR configuration
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
from database import (
    create_database,
    save_detection,
    get_all_detections,
    clear_all_detections
)

# ---------- App configuration ----------
st.set_page_config(
    page_title="VEHICLE.AI | Number Plate Monitoring",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)
create_database()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.onnx"
INPUT_SIZE = 416

# ---------- Visual design ----------
st.markdown("""
<style>
:root {
    --bg: #0b1120;
    --panel: #121d30;
    --panel2: #17253a;
    --line: #263852;
    --muted: #9aabc1;
    --text: #edf3fb;
    --accent: #35d0ba;
}
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: rgba(11,17,32,.88); }
[data-testid="stSidebar"] {
    background: #0e192a;
    border-right: 1px solid var(--line);
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
h1, h2, h3 { color: var(--text) !important; letter-spacing: -.02em; }
p, label, .stMarkdown { color: #d7e1ee; }
small, .muted { color: var(--muted); }
.hero {
    padding: 1.45rem 1.6rem;
    border: 1px solid var(--line);
    border-radius: 18px;
    background: linear-gradient(115deg, #14243a 0%, #102d3b 100%);
    margin-bottom: 1.2rem;
}
.eyebrow {
    color: var(--accent); text-transform: uppercase;
    letter-spacing: .16em; font-size: .72rem; font-weight: 800;
}
.hero-title { color: #f5f8fc; font-size: 2rem; font-weight: 800; margin: .25rem 0; }
.hero-copy { color: #b5c5d8; margin: 0; }
.metric-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 1rem 1.1rem;
    min-height: 112px;
}
.metric-label { color: var(--muted); font-size: .82rem; }
.metric-value { color: #f5f8fc; font-size: 1.75rem; font-weight: 800; margin-top: .3rem; }
.panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 1.1rem 1.2rem;
}
.pill {
    display: inline-block; padding: .28rem .62rem; border-radius: 99px;
    color: #7ce7d7; background: rgba(53,208,186,.12);
    border: 1px solid rgba(53,208,186,.25); font-size: .76rem; font-weight: 700;
}
div.stButton > button[kind="primary"] {
    background: #19a995; border: 1px solid #19a995; color: #061b1a;
    font-weight: 750; border-radius: 10px;
}
div.stButton > button { border-radius: 10px; }
[data-testid="stFileUploader"] section {
    background: #101c2e; border: 1px dashed #3a526f; border-radius: 12px;
}
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }
hr { border-color: var(--line); }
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
    """Run ONNX inference, recognize plate text, and return annotated image."""

    session = load_plate_model(MODEL_PATH)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    tensor, scale, pad_left, pad_top, original_w, original_h = prepare_image(image_rgb)
    prediction = session.run([output_name], {input_name: tensor})[0]
    prediction = np.asarray(prediction)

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

        # Undo letterbox padding and resize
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

        # Crop detected number plate
        plate_crop = image_rgb[y1:y2, x1:x2]

        recognized_text = "Not recognized"

        if plate_crop.size > 0:
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_RGB2GRAY)

            gray = cv2.resize(
                gray, None, fx=3, fy=3,
                interpolation=cv2.INTER_CUBIC
            )

            _, processed = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            ocr_text = pytesseract.image_to_string(
                processed,
                config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            recognized_text = "".join(
                char for char in ocr_text.upper()
                if char.isalnum()
            )

            if not recognized_text:
                recognized_text = "Not recognized"

        # Record detection date and time
        detection_time = datetime.now()

        detections.append({
            "Plate": len(detections) + 1,
            "Registration Number": recognized_text,
            "Date": detection_time.strftime("%Y-%m-%d"),
            "Time": detection_time.strftime("%H:%M:%S"),
            "Confidence": round(score, 3),
            "Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})"
        })

        # Draw bounding box
        cv2.rectangle(
            annotated, (x1, y1), (x2, y2),
            (0, 220, 120), 3
        )

        label = f"{recognized_text} ({score:.2f})"
        text_y = max(y1 - 10, 25)

        cv2.putText(
            annotated, label, (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 220, 120), 2, cv2.LINE_AA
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
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-label">{note}</div></div>',
        unsafe_allow_html=True,
    )


def add_records(found, source_name, source_type):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for item in found:
        record = {
            "Date and time": timestamp,
            "Source type": source_type,
            "Source": source_name,
            **item,
        }

        # Keep the existing session history
        st.session_state.detections.append(record)

        # Save permanently in SQLite
        save_detection(record)


def page_header(title, subtitle, tag="LOCAL PROTOTYPE"):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{tag}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<p class="hero-copy">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🚘 VEHICLE.AI")
    st.caption("INTELLIGENT VEHICLE MONITORING")
    st.markdown('<span class="pill">● SYSTEM WORKSPACE</span>', unsafe_allow_html=True)
    st.divider()
    page = st.radio(
        "WORKSPACE",
        ["Dashboard", "Image Detection", "Video Detection", "Webcam Detection", "Detection History"],
        label_visibility="visible",
    )
    st.divider()
    confidence = st.slider(
        "Detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Higher values filter out more low-confidence predictions.",
    )
    st.caption("Inference: ONNX Runtime · CPU")
    if MODEL_PATH.exists():
        st.success("Detection model found")
    else:
        st.error("Detection model missing")
    st.caption("Research prototype · Results require validation")

# ---------- Dashboard ----------
if page == "Dashboard":
    page_header(
        "Monitoring dashboard",
        "A central workspace for number-plate detection and review.",
        "OVERVIEW",
    )
    total_detections = len(st.session_state.detections)
    model_status = "Ready" if MODEL_PATH.exists() else "Missing"
    a, b, c, d = st.columns(4)
    with a:
        metric_card("TOTAL DETECTIONS", total_detections, "Saved this session")
    with b:
        metric_card("IMAGES PROCESSED", st.session_state.images_processed, "Image and webcam runs")
    with c:
        metric_card("MODEL STATUS", model_status, "ONNX · CPU provider")
    with d:
        metric_card("CONFIDENCE FILTER", f"{confidence:.0%}", "Current sidebar setting")

    st.write("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown("### Quick actions")
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.write("Choose an input source to start a detection session.")
        q1, q2, q3 = st.columns(3)
        with q1:
            st.markdown("**🖼️ Image**")
            st.caption("Upload a photo and inspect plate predictions.")
        with q2:
            st.markdown("**🎞️ Video**")
            st.caption("Upload and preview a video clip.")
        with q3:
            st.markdown("**📷 Webcam**")
            st.caption("Capture a still image from your camera.")
        st.caption("Use the navigation menu in the sidebar to open each workspace.")
        st.markdown("</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown("### Recent activity")
        if st.session_state.detections:
            recent = list(reversed(st.session_state.detections[-5:]))
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.info("No detections recorded yet. Start with an image to create your first record.")
    with right:
        st.markdown("### System modules")
        st.markdown(
            '<div class="panel">'
            '<p><span class="pill">AVAILABLE</span> Image-based plate detection</p>'
            '<p><span class="pill">AVAILABLE</span> Webcam photo capture</p>'
            '<p><span class="pill">PREVIEW</span> Video upload and preview</p>'
            '<hr><p>Planned next: frame-by-frame video analysis, OCR, persistent records, '
            'checkpoint metadata and calibrated speed estimation.</p></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.caption("Note: the current model is experimental. A detection is a prediction, not a verified plate reading.")

# ---------- Image detection ----------
elif page == "Image Detection":
    page_header("Image detection", "Upload a vehicle image and inspect the model's plate predictions.", "DETECTION")
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.info("Place best.onnx inside the project's models folder.")
    else:
        uploaded = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="image_upload",
        )
        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert("RGB")
                image_rgb = np.array(image)
                st.markdown("#### Input preview")
                st.image(image_rgb, use_container_width=True)
                if st.button("Run plate detection", type="primary", use_container_width=True):
                    with st.spinner("Running ONNX inference on CPU..."):
                        annotated, found = detect_plates(image_rgb, confidence)
                    st.session_state.images_processed += 1
                    add_records(found, uploaded.name, "Image")
                    st.session_state.latest_result = {
                        "source": uploaded.name,
                        "count": len(found),
                        "detections": found,
                    }
                    st.session_state["image_result_bytes"] = annotated
                    st.rerun()

                if st.session_state.latest_result and st.session_state.latest_result["source"] == uploaded.name:
                    st.divider()
                    st.markdown("#### Detection output")
                    result_col, details_col = st.columns([1.3, 1], gap="large")
                    with result_col:
                        st.image(st.session_state["image_result_bytes"], use_container_width=True)
                    with details_col:
                        count = st.session_state.latest_result["count"]
                        if count:
                            st.success(f"{count} possible plate region(s) detected.")
                            st.dataframe(st.session_state.latest_result["detections"], use_container_width=True, hide_index=True)
                        else:
                            st.warning("No plate regions detected at this threshold.")
                        st.caption("Predictions may be missed or incorrect. Validate results against labelled test images.")
            except Exception as exc:
                st.error(f"Could not process this image: {exc}")

# ---------- Video detection ----------
elif page == "Video Detection":
    page_header(
        "Video detection",
        "Process a video clip, detect possible number plates in sampled frames and review the annotated output.",
        "VIDEO INPUT",
    )
    if not MODEL_PATH.exists():
        st.error("Model file not found in the models folder.")
    else:
        uploaded = st.file_uploader(
            "Choose a video",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_upload",
        )
        sample_every = st.select_slider(
            "Process one frame every",
            options=[1, 2, 3, 5, 10],
            value=3,
            help="Higher values reduce CPU workload but may miss vehicles appearing briefly.",
        )
        if uploaded is not None:
            st.video(uploaded)
            if st.button("Start video detection", type="primary", use_container_width=True):
                input_path = None
                output_path = None
                cap = None
                writer = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as input_file:
                        input_file.write(uploaded.getvalue())
                        input_path = input_file.name

                    cap = cv2.VideoCapture(input_path)
                    if not cap.isOpened():
                        raise ValueError("The uploaded video could not be opened.")

                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if not np.isfinite(fps) or fps <= 0:
                        fps = 25.0
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                    if width <= 0 or height <= 0:
                        raise ValueError("The video has invalid frame dimensions.")

                    output_fps = max(fps / sample_every, 1.0)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as output_file:
                        output_path = output_file.name

                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
                    if not writer.isOpened():
                        raise ValueError("Could not create the annotated output video.")

                    progress = st.progress(0)
                    status = st.empty()
                    frame_index = 0
                    processed_frames = 0
                    total_found = 0
                    video_records = []

                    while True:
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break

                        if frame_index % sample_every == 0:
                            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                            annotated_rgb, found = detect_plates(frame_rgb, confidence)
                            output_frame = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                            processed_frames += 1
                            total_found += len(found)

                            for item in found:
                                video_records.append({
                                    "Frame": frame_index,
                                    **item,
                                })
                        else:
                            output_frame = frame_bgr

                        writer.write(output_frame)
                        frame_index += 1

                        if total_frames > 0:
                            progress.progress(min(frame_index / total_frames, 1.0))
                        status.write(
                            f"Processed {frame_index} / {total_frames if total_frames > 0 else '?'} frames "
                            f"· Analysed {processed_frames} frames · Possible plate regions: {total_found}"
                        )

                    cap.release()
                    cap = None
                    writer.release()
                    writer = None
                    progress.progress(1.0)
                    status.success(
                        f"Video processing complete. Analysed {processed_frames} frames "
                        f"and found {total_found} possible plate region(s)."
                    )

                    with open(output_path, "rb") as result_file:
                        output_bytes = result_file.read()

                    st.session_state["video_output_bytes"] = output_bytes
                    st.session_state["video_output_name"] = f"{Path(uploaded.name).stem}_annotated.mp4"
                    st.session_state["video_detection_summary"] = {
                        "frames": processed_frames,
                        "detections": total_found,
                        "records": video_records,
                    }

                    add_records(
                        [{"Plate": f"Frame {r['Frame']}", "Confidence": r["Confidence"],
                          "Box (x1, y1, x2, y2)": r["Box (x1, y1, x2, y2)"]}
                         for r in video_records],
                        uploaded.name,
                        "Video",
                    )
                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")
                finally:
                    if cap is not None:
                        cap.release()
                    if writer is not None:
                        writer.release()
                    for temporary_path in (input_path, output_path):
                        if temporary_path and Path(temporary_path).exists():
                            try:
                                Path(temporary_path).unlink()
                            except OSError:
                                pass

            if "video_output_bytes" in st.session_state:
                st.divider()
                st.markdown("#### Annotated video")
                summary = st.session_state.get("video_detection_summary", {})
                m1, m2 = st.columns(2)
                with m1:
                    metric_card("ANALYSED FRAMES", summary.get("frames", 0))
                with m2:
                    metric_card("POSSIBLE PLATE REGIONS", summary.get("detections", 0))
                st.video(st.session_state["video_output_bytes"])
                st.download_button(
                    "⬇️ Download annotated video",
                    data=st.session_state["video_output_bytes"],
                    file_name=st.session_state.get("video_output_name", "annotated_video.mp4"),
                    mime="video/mp4",
                )
                st.caption(
                    "Only selected frames are analysed. Frames between samples remain unchanged. "
                    "This prototype's detections are experimental and may be inaccurate."
                )

# ---------- Webcam detection ----------
elif page == "Webcam Detection":
    page_header("Webcam capture", "Capture a still image from your camera and run plate detection.", "LIVE INPUT")
    if not MODEL_PATH.exists():
        st.error("Model file not found in the models folder.")
    else:
        camera_photo = st.camera_input("Take a photo")
        if camera_photo is not None:
            if st.button("Detect plates in captured photo", type="primary", use_container_width=True):
                try:
                    camera_image = Image.open(camera_photo).convert("RGB")
                    camera_rgb = np.array(camera_image)
                    with st.spinner("Running ONNX inference on CPU..."):
                        annotated, found = detect_plates(camera_rgb, confidence)
                    st.session_state.images_processed += 1
                    add_records(found, "Webcam capture", "Webcam")
                    st.session_state.latest_result = {
                        "source": "Webcam capture",
                        "count": len(found),
                        "detections": found,
                    }
                    st.session_state["webcam_result_bytes"] = annotated
                    st.rerun()
                except Exception as exc:
                    st.error(f"Detection failed: {exc}")
            if st.session_state.latest_result and st.session_state.latest_result["source"] == "Webcam capture":
                st.divider()
                st.image(st.session_state["webcam_result_bytes"], caption="Annotated webcam image", use_container_width=True)
                if st.session_state.latest_result["count"]:
                    st.success(f'{st.session_state.latest_result["count"]} possible plate region(s) detected.')
                    st.dataframe(st.session_state.latest_result["detections"], use_container_width=True, hide_index=True)
                else:
                    st.warning("No plate regions detected at this confidence threshold.")


# ---------- Detection history ----------
elif page == "Detection History":
    page_header(
        "Detection history",
        "Review, filter and export permanently saved detections.",
        "ACTIVITY LOG"
    )

    import csv
    import io

    # Retrieve records from SQLite
    database_records = get_all_detections()

    all_records = [
        {
            "ID": row["id"],
            "Registration Number": row["registration_number"],
            "Date": row["detection_date"],
            "Time": row["detection_time"],
            "Source type": row["source_type"],
            "Source": row["source_name"],
            "Confidence": row["confidence"],
            "Box (x1, y1, x2, y2)": row["bounding_box"]
        }
        for row in database_records
    ]

    if all_records:
        search = st.text_input(
            "Search by registration number, source, date or source type"
        )

        if search:
            query = search.casefold()
            records = [
                record for record in all_records
                if query in " ".join(
                    str(value) for value in record.values()
                ).casefold()
            ]
        else:
            records = list(all_records)

        st.caption(f"{len(records)} matching record(s)")

        st.dataframe(
            records,
            use_container_width=True,
            hide_index=True
        )

        # CSV export
        if records:
            csv_buffer = io.StringIO()
            fieldnames = list(records[0].keys())

            writer = csv.DictWriter(
                csv_buffer,
                fieldnames=fieldnames
            )
            writer.writeheader()
            writer.writerows(records)

            st.download_button(
                "⬇️ Download records as CSV",
                data=csv_buffer.getvalue().encode("utf-8"),
                file_name="vehicle_detection_history.csv",
                mime="text/csv"
            )

        # Clear permanent database history
        if st.button("Clear all detection history", type="secondary"):
            clear_all_detections()
            st.session_state.detections = []
            st.session_state.images_processed = 0
            st.session_state.latest_result = None
            st.success("Detection history cleared successfully!")
            st.rerun()

    else:
        st.info(
            "No detection records yet. Run image, video or webcam detection first."
        )

st.markdown("---")
st.caption(
    "VEHICLE.AI · Local research prototype · ONNX Runtime CPU inference"
)
