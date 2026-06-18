import streamlit as st
import numpy as np
import cv2
import joblib
import tempfile
import soundfile as sf
import plotly.graph_objects as go

from moviepy import VideoFileClip
from PIL import Image
from skimage.feature import hog

# --------------------------------
# PAGE CONFIG
# --------------------------------
st.set_page_config(
    page_title="Pet Emotion Dashboard",
    page_icon="🐾",
    layout="wide"
)

# --------------------------------
# LOAD MODEL
# --------------------------------
try:
    model = joblib.load("dog_emotion_model.pkl")
except Exception as e:
    st.error("❌ dog_emotion_model.pkl not found")
    st.stop()

# --------------------------------
# LOAD SCALER
# --------------------------------
try:
    scaler = joblib.load("scaler.pkl")
except Exception as e:
    scaler = None

# --------------------------------
# LABELS (MATCHES TRAINING CONFIG)
# --------------------------------
emotion_labels = {
    0: "😳 Alert",
    1: "😠 Angry",
    2: "😢 Sad",
    3: "😊 Happy",
    4: "😌 Relax"
}

# --------------------------------
# PREMIUM CSS
# --------------------------------
st.markdown("""
<style>
/* =========================
   BACKGROUND
========================= */
.stApp{
    background:
    radial-gradient(circle at top left, rgba(147,51,234,0.30), transparent 25%),
    radial-gradient(circle at top right, rgba(59,130,246,0.25), transparent 25%),
    radial-gradient(circle at bottom, rgba(236,72,153,0.15), transparent 30%),
    linear-gradient(145deg, #050816, #0f172a, #111827, #1e1b4b);
    background-attachment: fixed;
    color:white;
}

/* =========================
   SHINY GLOW EFFECT
========================= */
.stApp::before{
    content:"";
    position:fixed;
    top:-200px; left:-200px;
    width:400px; height:400px;
    background: radial-gradient(circle, rgba(139,92,246,0.18), transparent 70%);
    filter: blur(100px);
    z-index:-1;
}
.stApp::after{
    content:"";
    position:fixed;
    bottom:-200px; right:-200px;
    width:400px; height:400px;
    background: radial-gradient(circle, rgba(59,130,246,0.15), transparent 70%);
    filter: blur(100px);
    z-index:-1;
}

/* =========================
   HIDE STREAMLIT
========================= */
#MainMenu { visibility:hidden; }
footer { visibility:hidden; }
header { visibility:hidden; }

/* =========================
   PAGE SPACING
========================= */
.block-container{
    padding-top:1rem;
    padding-left:2rem;
    padding-right:2rem;
}

/* =========================
   SIDEBAR
========================= */
section[data-testid="stSidebar"]{
    background: linear-gradient(180deg, #111827, #312e81);
}

/* =========================
   TITLE
========================= */
.main-title{
    text-align:center;
    font-size:58px;
    font-weight:900;
    background: linear-gradient(90deg, #ffffff, #c084fc, #60a5fa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sub-title{
    text-align:center;
    color:#d1d5db;
    font-size:18px;
    margin-bottom:30px;
}

/* =========================
   GLASSY UPLOAD CARD
========================= */
.upload-card{
    position:relative;
    overflow:hidden;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius:28px;
    padding:22px;
    text-align:center;
    backdrop-filter: blur(18px);
    box-shadow: 0 8px 35px rgba(0,0,0,0.35);
    transition:0.3s ease;
}
.upload-card:hover{
    transform: translateY(-4px);
    box-shadow: 0 0 40px rgba(139,92,246,0.35);
}
.upload-card::before{
    content:"";
    position:absolute;
    top:-50%; left:-60%;
    width:50%; height:220%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.10), transparent);
    transform: rotate(25deg);
    transition:0.7s;
}
.upload-card:hover::before{ left:130%; }

/* =========================
   RESULT CARD
========================= */
.result-card{
    background: rgba(255,255,255,0.08);
    border-radius:28px;
    padding:22px;
    border: 1px solid rgba(255,255,255,0.10);
    backdrop-filter: blur(20px);
    box-shadow: 0 8px 35px rgba(0,0,0,0.35);
}

/* =========================
   REMOVE WHITE UPLOAD AREA
========================= */
[data-testid="stFileUploader"]{
    background: transparent !important;
    border:none !important;
    padding:0 !important;
}
[data-testid="stFileUploaderDropzone"]{
    background: transparent !important;
    border:none !important;
}

/* =========================
   UPLOAD BUTTON
========================= */
button[kind="secondary"]{
    background: linear-gradient(90deg, #8b5cf6, #3b82f6) !important;
    color:white !important;
    border:none !important;
    border-radius:16px !important;
    font-weight:bold !important;
}

/* =========================
   RECOMMENDATION BOX
========================= */
.recommend-box{
    background: linear-gradient(135deg, rgba(34,197,94,0.20), rgba(16,185,129,0.15));
    border-left: 5px solid #22c55e;
    border-radius:18px;
    padding:16px;
    margin-top:15px;
    font-weight:600;
}

/* =========================
   TEXT
========================= */
h1,h2,h3,h4,h5,h6, p,label,div{
    color:white !important;
}

/* =========================
   IMAGE PREVIEW
========================= */
img{ border-radius:18px; }
</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------
with st.sidebar:
    st.title("🐾 Pet Emotion AI")
    st.markdown("---")
    st.success("📷 Image Analysis")
    st.success("🎤 Audio Analysis")
    st.success("🎥 Video Analysis")
    st.markdown("---")
    st.info("Premium AI Dashboard")

# --------------------------------
# TITLE
# --------------------------------
st.markdown("""
<div class="main-title">🐾 Pet Emotion & Stress Detection</div>
<div class="sub-title">Premium AI Dashboard for Pet Emotion Analysis</div>
""", unsafe_allow_html=True)

# --------------------------------
# UPLOAD SECTION
# --------------------------------
col1, col2, col3 = st.columns(3)

image_file = None
audio_file = None
video_file = None

with col1:
    st.markdown('<div class="upload-card"><h3 style="text-align:center; margin-bottom:15px;">📷 Image Upload</h3>', unsafe_allow_html=True)
    image_file = st.file_uploader("", type=["jpg", "jpeg", "png"], key="image")
    if image_file is not None:
        image = Image.open(image_file)
        st.image(image, width=130)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown('<div class="upload-card"><h3 style="text-align:center; margin-bottom:15px;">🎤 Audio Upload</h3>', unsafe_allow_html=True)
    audio_file = st.file_uploader("", type=["wav", "mp3", "mp4"], key="audio")
    if audio_file is not None:
        st.audio(audio_file)
    st.markdown("</div>", unsafe_allow_html=True)

with col3:
    st.markdown('<div class="upload-card"><h3 style="text-align:center; margin-bottom:15px;">🎥 Video Upload</h3>', unsafe_allow_html=True)
    video_file = st.file_uploader("", type=["mp4", "avi", "mov"], key="video")
    if video_file is not None:
        st.video(video_file)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --------------------------------
# DEFAULT STRESS & PLACEHOLDER
# --------------------------------
stress_value = 0

st.markdown("""
<div class='result-card' style='margin-top:25px; margin-bottom:25px;'>
<h2 style='text-align:center; margin-bottom:10px;'>🧠 Stress Level Prediction</h2>
</div>
""", unsafe_allow_html=True)

gauge_placeholder = st.empty()

# --------------------------------
# PREDICTION DASHBOARD
# --------------------------------
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div class='result-card' style='margin-top:20px; margin-bottom:35px;'>
<h2 style='text-align:center; margin:0;'>📊 Prediction Dashboard</h2>
</div>
""", unsafe_allow_html=True)

pred1, pred2, pred3 = st.columns(3)

with pred1:
    st.markdown("<div class='result-card'><h3 style='text-align:center; margin-bottom:20px;'>📷 Image Prediction</h3>", unsafe_allow_html=True)
    image_result_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

with pred2:
    st.markdown("<div class='result-card'><h3 style='text-align:center; margin-bottom:20px;'>🎤 Audio Prediction</h3>", unsafe_allow_html=True)
    audio_result_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

with pred3:
    st.markdown("<div class='result-card'><h3 style='text-align:center; margin-bottom:20px;'>🎥 Video Prediction</h3>", unsafe_allow_html=True)
    video_result_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------
# IMAGE PREDICTION RUNTIME
# --------------------------------
if image_file is not None:
    try:
        image = Image.open(image_file)
        img = np.array(image)

        # Convert layout from RGB (PIL format) to BGR (OpenCV pipeline format)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # Exact extraction matching your pipeline logic
        img = cv2.resize(img, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.equalizeHist(img)

        features = hog(
            img,
            orientations=12,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
            visualize=False
        )
        
        mean_val = np.mean(img)
        std_val = np.std(img)
        features = np.concatenate([features, [mean_val, std_val]])
        features = features.reshape(1, -1)

        if scaler is not None:
            features = scaler.transform(features)
            prediction = model.predict(features)

        emotion = emotion_labels.get(prediction[0], "Unknown")

        if "Angry" in emotion:
            image_stress = 90
            image_recommendation = "Pet may feel stressed. Provide a calm and quiet environment."
        elif "Alert" in emotion:
            image_stress = 70
            image_recommendation = "Pet is highly vigilant. Monitor closely for changes."
        elif "Sad" in emotion:
            image_stress = 55
            image_recommendation = "Pet appears gloomy or isolated. Offer care or comfort items."
        elif "Happy" in emotion:
            image_stress = 25
            image_recommendation = "Pet looks happy and active. Playtime is recommended."
        else:
            image_stress = 10
            image_recommendation = "Pet appears relaxed and comfortable."

        stress_value = image_stress

        with image_result_placeholder.container():
            st.success(f"Emotion: {emotion}")
            st.info(f"Stress Level: {image_stress}%")
            st.markdown(f"<div class='recommend-box'>🐾 {image_recommendation}</div>", unsafe_allow_html=True)

    except Exception as e:
        st.error("❌ Image prediction failed")
        st.write(e)

# --------------------------------
# AUDIO PREDICTION RUNTIME
# --------------------------------
if audio_file is not None:
    try:
        suffix = "." + audio_file.name.split(".")[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_file.read())
            temp_audio = tmp.name

        if audio_file.name.lower().endswith(".mp4"):
            video = VideoFileClip(temp_audio)
            audio_path = "temp_audio.wav"
            video.audio.write_audiofile(audio_path, logger=None)
            y, sr = sf.read(audio_path)
        else:
            y, sr = sf.read(temp_audio)

        if len(y.shape) > 1:
            y = np.mean(y, axis=1)

        rms = np.sqrt(np.mean(np.square(y)))

        if rms > 0.1:
            emotion = "😠 Angry"
            audio_stress = 85
            audio_recommendation = "Pet may be stressed. Reduce loud noises."
        elif rms > 0.03:
            emotion = "😊 Happy"
            audio_stress = 35
            audio_recommendation = "Pet sounds energetic and playful."
        else:
            emotion = "😌 Relax"
            audio_stress = 15
            audio_recommendation = "Pet sounds calm and peaceful."

        stress_value = audio_stress

        with audio_result_placeholder.container():
            st.success(f"Emotion: {emotion}")
            st.info(f"Stress Level: {audio_stress}%")
            st.markdown(f"<div class='recommend-box'>🐾 {audio_recommendation}</div>", unsafe_allow_html=True)

    except Exception as e:
        st.error("❌ Audio analysis failed")
        st.write(e)

# --------------------------------
# VIDEO PREDICTION RUNTIME
# --------------------------------
if video_file is not None:
    try:
        temp_video = "temp_video.mp4"
        with open(temp_video, "wb") as f:
            f.write(video_file.read())

        cap = cv2.VideoCapture(temp_video)
        success, frame = cap.read()

        if success:
            frame = cv2.resize(frame, (224, 224))
            if len(frame.shape) == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.equalizeHist(frame)
            
            features = hog(
                frame,
                orientations=12,
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                transform_sqrt=True,
                visualize=False
            )

            mean_val = np.mean(frame)
            std_val = np.std(frame)
            features = np.concatenate([features, [mean_val, std_val]])
            features = features.reshape(1, -1)

            if scaler is not None:
                features = scaler.transform(features)
                prediction = model.predict(features)

            emotion = emotion_labels.get(prediction[0], "Unknown")

            if "Angry" in emotion:
                video_stress = 90
                video_recommendation = "Pet may be stressed. Reduce environmental disturbances."
            elif "Alert" in emotion:
                video_stress = 70
                video_recommendation = "Pet shows heightened alertness in video snapshot."
            elif "Sad" in emotion:
                video_stress = 55
                video_recommendation = "Pet exhibits low activity or withdrawn characteristics."
            elif "Happy" in emotion:
                video_stress = 30
                video_recommendation = "Pet appears happy and active."
            else:
                video_stress = 10
                video_recommendation = "Pet appears calm and relaxed."

            stress_value = video_stress

            with video_result_placeholder.container():
                st.success(f"Emotion: {emotion}")
                st.info(f"Stress Level: {video_stress}%")
                st.markdown(f"<div class='recommend-box'>🐾 {video_recommendation}</div>", unsafe_allow_html=True)

        cap.release()

    except Exception as e:
        st.error("❌ Video prediction failed")
        st.write(e)

# --------------------------------
# DYNAMIC GAUGE RE-RENDER
# --------------------------------
fig = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=stress_value,
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {
                "color": "red" if stress_value > 70 else "orange" if stress_value > 30 else "green"
            },
            "bgcolor": "rgba(255,255,255,0.08)"
        }
    )
)

fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    font={"color": "white"},
    height=280
)

gauge_placeholder.plotly_chart(fig, use_container_width=True)