import streamlit as st
from datetime import datetime

st.set_page_config(
    page_title="Intelligent Vehicle Monitoring",
    page_icon="🚘",
    layout="wide",
)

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

# ---------- Navigation ----------
st.sidebar.title("🚘 Vehicle Monitor")
st.sidebar.caption("Intelligent Number Plate Detection")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Image Detection", "Video Detection", "Webcam Detection", "Detection History"],
)
st.sidebar.divider()
st.sidebar.caption("Prototype • Local application")

# Temporary demo counters. Real database values will be connected later.
if "detections" not in st.session_state:
    st.session_state.detections = []

def metric(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )

# ---------- Pages ----------
if page == "Dashboard":
    st.markdown('<div class="main-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Overview of the number plate monitoring system</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        metric("Total detections", len(st.session_state.detections))
    with c2:
        metric("Images processed", "0")
    with c3:
        metric("System status", "Ready")

    st.write("")
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown('<div class="panel"><h3>Getting started</h3>'
                    '<p>Choose Image Detection to upload a vehicle image, '
                    'Video Detection to select a video, or Webcam Detection '
                    'to use your computer camera.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><h3>Planned modules</h3>'
                    '<p>YOLOv8 plate detection<br>EasyOCR text recognition<br>'
                    'SQLite detection records<br>Date, time and camera location</p></div>',
                    unsafe_allow_html=True)

elif page == "Image Detection":
    st.markdown('<div class="main-title">Image Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Upload a vehicle image to prepare it for number plate detection.</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        st.image(uploaded, caption="Uploaded image", use_container_width=True)
        st.info("Image upload is working. YOLOv8 detection will be connected in the next development step.")

elif page == "Video Detection":
    st.markdown('<div class="main-title">Video Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Upload a video for frame-by-frame processing.</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov"], key="video")
    if uploaded:
        st.video(uploaded)
        st.info("Video upload is working. Plate detection on video frames will be added next.")

elif page == "Webcam Detection":
    st.markdown('<div class="main-title">Webcam Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Camera input preview.</div>', unsafe_allow_html=True)
    st.warning("Webcam streaming and live detection are not connected yet.")
    st.camera_input("Take a test photo with your webcam")

elif page == "Detection History":
    st.markdown('<div class="main-title">Detection History</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Records will appear here after detection and database integration.</div>', unsafe_allow_html=True)
    if st.session_state.detections:
        st.dataframe(st.session_state.detections, use_container_width=True)
    else:
        st.info("No detection records yet.")
