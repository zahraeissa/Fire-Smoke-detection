"""
Fire & Smoke Detection - Streamlit front end
Dataset: https://universe.roboflow.com/fireandsmokepart1/fireandsmokedataset1

Run:   streamlit run app.py
Needs: pip install streamlit ultralytics opencv-python-headless pillow numpy

Setup:
  1. Put your trained weights next to this file as  best.pt  (or change the path in the sidebar).
  2. Optional: put a fire/smoke photo next to this file as  background.jpg  for a photo background.
     Without it, the app uses a built-in glowing ember + smoke gradient.
"""

import base64
import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Fire & Smoke Watch",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_MODEL_PATH = "best.pt"
BACKGROUND_FILE = "background.jpg"


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
def background_css() -> str:
    """Use background.jpg if present, otherwise a CSS ember-and-smoke gradient."""
    if os.path.exists(BACKGROUND_FILE):
        with open(BACKGROUND_FILE, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        return (
            "linear-gradient(rgba(5,3,3,0.80), rgba(5,3,3,0.92)), "
            f"url('data:image/jpeg;base64,{encoded}') center / cover fixed"
        )
    return (
        "radial-gradient(ellipse 70% 45% at 50% 108%, rgba(255,90,20,0.55), transparent 70%), "
        "radial-gradient(ellipse 40% 30% at 18% 100%, rgba(200,30,20,0.40), transparent 70%), "
        "radial-gradient(ellipse 45% 35% at 85% 20%, rgba(120,120,125,0.14), transparent 70%), "
        "radial-gradient(ellipse 60% 40% at 30% 10%, rgba(90,90,95,0.16), transparent 70%), "
        "linear-gradient(180deg, #0a0707 0%, #050303 100%) fixed"
    )


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Inter:wght@400;500;600&display=swap');

        :root {{
            --ink: #050303;
            --panel: rgba(18, 12, 12, 0.78);
            --edge: rgba(255, 120, 60, 0.22);
            --ember: #ff6a1a;
            --blaze: #e5251b;
            --ash: #b9b2ae;
            --smoke: #8e9399;
        }}

        .stApp {{ background: {background_css()}; font-family: 'Inter', sans-serif; color: #f1ebe7; }}
        header[data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{ padding-top: 2rem; max-width: 1200px; }}

        h1, h2, h3 {{ font-family: 'Barlow Condensed', sans-serif !important; letter-spacing: 0.01em; }}

        /* Hero */
        .hero {{ padding: 1.4rem 0 0.4rem 0; }}
        .hero h1 {{
            font-size: 3.6rem; line-height: 1; margin: 0; font-weight: 700;
            background: linear-gradient(90deg, #ffb347 0%, var(--ember) 45%, var(--blaze) 100%);
            -webkit-background-clip: text; background-clip: text; color: transparent;
        }}
        .hero p {{ color: var(--ash); font-size: 1.05rem; max-width: 46rem; margin-top: 0.7rem; line-height: 1.6; }}

        /* Panels */
        .panel {{
            background: var(--panel); border: 1px solid var(--edge); border-radius: 10px;
            padding: 1rem 1.2rem; backdrop-filter: blur(6px);
        }}
        .panel-title {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.25rem; color: #ffd2b0; margin-bottom: 0.4rem; }}

        /* Status banner (the one loud element) */
        .status {{ border-radius: 10px; padding: 1.1rem 1.4rem; margin: 1rem 0; border: 1px solid; }}
        .status h3 {{ margin: 0; font-size: 1.7rem; }}
        .status p {{ margin: 0.25rem 0 0 0; color: #ead9d0; }}
        .status.fire {{
            background: linear-gradient(90deg, rgba(229,37,27,0.38), rgba(255,106,26,0.14));
            border-color: var(--blaze); animation: pulse 1.6s ease-in-out infinite;
        }}
        .status.smoke {{
            background: linear-gradient(90deg, rgba(255,106,26,0.28), rgba(142,147,153,0.14));
            border-color: var(--ember);
        }}
        .status.clear {{
            background: rgba(40, 90, 60, 0.22); border-color: rgba(90, 190, 130, 0.5);
        }}
        @keyframes pulse {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(229,37,27,0.55); }}
            50%      {{ box-shadow: 0 0 22px 4px rgba(229,37,27,0.45); }}
        }}
        @media (prefers-reduced-motion: reduce) {{ .status.fire {{ animation: none; }} }}

        /* Metrics */
        div[data-testid="stMetric"] {{
            background: var(--panel); border: 1px solid var(--edge); border-radius: 10px; padding: 0.8rem 1rem;
        }}
        div[data-testid="stMetricValue"] {{ color: var(--ember); font-family: 'Barlow Condensed', sans-serif; font-size: 2.2rem; }}
        div[data-testid="stMetricLabel"] {{ color: var(--ash); }}

        /* Tabs */
        button[data-baseweb="tab"] {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.2rem; color: var(--ash); }}
        button[data-baseweb="tab"][aria-selected="true"] {{ color: var(--ember); }}
        div[data-baseweb="tab-highlight"] {{ background-color: var(--ember) !important; }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{ background: rgba(8,5,5,0.94); border-right: 1px solid var(--edge); }}

        /* Uploader and buttons */
        div[data-testid="stFileUploader"] section {{
            background: rgba(255,106,26,0.05); border: 1px dashed rgba(255,120,60,0.45); border-radius: 10px;
        }}
        .stButton > button, .stDownloadButton > button {{
            background: linear-gradient(90deg, var(--blaze), var(--ember)); color: white; border: none;
            border-radius: 8px; font-weight: 600; padding: 0.55rem 1.4rem;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{ filter: brightness(1.12); color: white; }}
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{ outline: 2px solid #ffd2b0; }}
        .stProgress > div > div > div > div {{ background-color: var(--ember); }}

        .footer {{ color: var(--smoke); font-size: 0.85rem; margin-top: 2.5rem; text-align: center; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading detection model...")
def load_model(path: str):
    """Load the trained detector. Swap this out if your model is not an Ultralytics YOLO."""
    from ultralytics import YOLO

    return YOLO(path)


def run_detection(model, frame_bgr: np.ndarray, conf: float):
    """
    Run the existing model on one BGR frame.
    Returns (annotated BGR frame, list of (label, confidence)).
    """
    result = model.predict(frame_bgr, conf=conf, verbose=False)[0]
    annotated = result.plot()  # draws labeled boxes with confidence

    detections = []
    for box in result.boxes:
        label = str(model.names[int(box.cls[0])])
        detections.append((label, float(box.conf[0])))
    return annotated, detections


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def summarize(detections):
    fire = [c for l, c in detections if "fire" in l.lower()]
    smoke = [c for l, c in detections if "smoke" in l.lower()]
    return fire, smoke


def show_status(fire, smoke) -> None:
    if fire:
        st.markdown(
            f"""<div class="status fire"><h3>🔥 Fire detected</h3>
            <p>{len(fire)} fire instance(s) found{f" and {len(smoke)} smoke instance(s)" if smoke else ""}.
            Highest confidence {max(fire):.0%}. Verify the scene and follow your emergency procedure.</p></div>""",
            unsafe_allow_html=True,
        )
    elif smoke:
        st.markdown(
            f"""<div class="status smoke"><h3>💨 Smoke detected</h3>
            <p>{len(smoke)} smoke instance(s) found. Highest confidence {max(smoke):.0%}.
            Smoke can be an early sign of fire, so check the area.</p></div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """<div class="status clear"><h3>✅ No fire or smoke detected</h3>
            <p>Nothing above the current confidence threshold. Lower the threshold in the sidebar to see weaker detections.</p></div>""",
            unsafe_allow_html=True,
        )


def show_metrics(fire, smoke, detections) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total detections", len(detections))
    c2.metric("Fire", len(fire))
    c3.metric("Smoke", len(smoke))
    best = max((c for _, c in detections), default=0)
    c4.metric("Top confidence", f"{best:.0%}" if detections else "-")


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
def image_tab(model, conf: float) -> None:
    file = st.file_uploader(
        "Drag and drop an image, or browse", type=["jpg", "jpeg", "png"], key="img_upload"
    )
    if not file:
        st.info("Upload a JPG or PNG to scan it for fire and smoke.")
        return

    image = Image.open(file).convert("RGB")
    frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    with st.spinner("Analyzing image..."):
        annotated, detections = run_detection(model, frame_bgr, conf)

    fire, smoke = summarize(detections)
    show_status(fire, smoke)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel-title">Original</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
    with right:
        st.markdown('<div class="panel-title">Detection result</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    show_metrics(fire, smoke, detections)

    if detections:
        with st.expander("Detection details"):
            for i, (label, c) in enumerate(sorted(detections, key=lambda d: -d[1]), 1):
                st.write(f"**{i}. {label}**")
                st.progress(min(c, 1.0), text=f"Confidence {c:.1%}")


def video_tab(model, conf: float, frame_step: int) -> None:
    file = st.file_uploader(
        "Drag and drop a video, or browse", type=["mp4", "avi", "mov", "mkv"], key="vid_upload"
    )
    if not file:
        st.info("Upload a short video (MP4, AVI, MOV, MKV) to scan every frame for fire and smoke.")
        return

    st.video(file)
    if not st.button("Start detection", key="start_video"):
        return

    # Save the upload so OpenCV can read it
    suffix = os.path.splitext(file.name)[1] or ".mp4"
    src = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    src.write(file.getbuffer())
    src.close()

    cap = cv2.VideoCapture(src.name)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    banner = st.empty()
    preview = st.empty()
    progress = st.progress(0.0, text="Starting...")

    frames_with_fire = frames_with_smoke = frames_scanned = 0
    first_fire_t = first_smoke_t = None
    peak_fire = peak_smoke = 0.0
    last_annotated = None
    idx = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        if idx % frame_step == 0:
            annotated, detections = run_detection(model, frame, conf)
            last_annotated = annotated
            frames_scanned += 1
            fire, smoke = summarize(detections)
            t = idx / fps

            if fire:
                frames_with_fire += 1
                peak_fire = max(peak_fire, max(fire))
                first_fire_t = t if first_fire_t is None else first_fire_t
            if smoke:
                frames_with_smoke += 1
                peak_smoke = max(peak_smoke, max(smoke))
                first_smoke_t = t if first_smoke_t is None else first_smoke_t

            preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            if fire:
                banner.error(f"🔥 Fire detected at {t:.1f}s (confidence {max(fire):.0%})")
            elif smoke:
                banner.warning(f"💨 Smoke detected at {t:.1f}s (confidence {max(smoke):.0%})")
            else:
                banner.success("Scanning... no fire or smoke in this frame")

        writer.write(last_annotated if last_annotated is not None else frame)
        idx += 1
        progress.progress(min(idx / total, 1.0), text=f"Frame {idx} of {total}")

    cap.release()
    writer.release()
    os.unlink(src.name)
    progress.empty()
    banner.empty()

    # Final report
    fire_found, smoke_found = frames_with_fire > 0, frames_with_smoke > 0
    st.markdown(
        f"""<div class="status {'fire' if fire_found else 'smoke' if smoke_found else 'clear'}">
        <h3>{'🔥 Fire detected in this video' if fire_found else '💨 Smoke detected in this video' if smoke_found else '✅ No fire or smoke detected'}</h3>
        <p>Scanned {frames_scanned} frames.
        {f"Fire first appears at {first_fire_t:.1f}s (peak confidence {peak_fire:.0%}). " if fire_found else ""}
        {f"Smoke first appears at {first_smoke_t:.1f}s (peak confidence {peak_smoke:.0%})." if smoke_found else ""}</p></div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Frames scanned", frames_scanned)
    c2.metric("Frames with fire", frames_with_fire)
    c3.metric("Frames with smoke", frames_with_smoke)

    with open(out_path, "rb") as f:
        st.download_button("Download annotated video", f.read(), "fire_smoke_result.mp4", "video/mp4")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    inject_css()

    with st.sidebar:
        st.markdown("### Controls")
        conf = st.slider(
            "Confidence threshold", 0.05, 0.95, 0.40, 0.05,
            help="Only detections at or above this score are shown. Raise it to reduce false alarms; lower it to catch more.",
        )
        frame_step = st.select_slider(
            "Video speed", options=[1, 2, 3, 5, 10], value=3,
            format_func=lambda n: "Every frame" if n == 1 else f"Every {n}th frame",
            help="Scanning fewer frames makes video processing faster.",
        )
        model_path = st.text_input("Model weights", DEFAULT_MODEL_PATH)
        st.caption("Trained on the Roboflow *Fire and Smoke* dataset. Classes: fire, smoke.")

    st.markdown(
        """
        <div class="hero">
          <h1>Fire &amp; Smoke Watch</h1>
          <p>An AI detection system that scans images and video for fire and smoke. Each detection is
          outlined with a labeled box and a confidence score, so you can spot danger early and
          judge how reliable each alert is.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not os.path.exists(model_path):
        st.error(f"Model file not found: `{model_path}`. Place your trained weights there or update the path in the sidebar.")
        st.stop()

    model = load_model(model_path)

    tab_img, tab_vid = st.tabs(["Image detection", "Video detection"])
    with tab_img:
        image_tab(model, conf)
    with tab_vid:
        video_tab(model, conf, frame_step)

    st.markdown(
        '<div class="footer">AI predictions can miss real fires or flag harmless scenes. '
        "Use this tool to support, not replace, certified fire safety systems.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
