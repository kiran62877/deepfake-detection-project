import os
import cv2
import torch
import joblib
import numpy as np
import streamlit as st
from facenet_pytorch import MTCNN, InceptionResnetV1

# ===================== CONFIG (match your training/eval script) =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRAMES_PER_VIDEO = 12                 # <-- same as training script
MIN_FACE_PROB = 0.75
LAPLACIAN_VAR_THR = 25

DISC_W, LR_W = 0.7, 0.3              # <-- same as training script (weighted fusion)
UNCERTAINTY_MARGIN = 0.05            # <-- same as training script

st.set_page_config(page_title="DeepFake Detection", layout="wide")

# ===================== GLOBAL STYLES =====================
st.markdown(
    """
<style>
body, .stApp {
    background-color: lavender;
    color: #1a1a1a;
    font-family: 'Segoe UI', sans-serif;
}
.big-title {
    font-size: 36px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 10px;
}
.subtext {
    text-align: center;
    font-size: 16px;
    color: #555;
    margin-bottom: 30px;
}
.result-box {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 25px;
}
.result-real {
    background-color: #d4edda;
    color: #155724;
    border: 1px solid #c3e6cb;
}
.result-fake {
    background-color: #f8d7da;
    color: #721c24;
    border: 1px solid #f5c6cb;
}
.result-uncertain {
    background-color: #fff3cd;
    color: #856404;
    border: 1px solid #ffeeba;
}
.metric-container {
    display: flex;
    justify-content: center;
    gap: 25px;
    margin-top: 15px;
    flex-wrap: wrap;
}
.metric-box {
    background-color: #ffffff;
    border-radius: 12px;
    box-shadow: 0px 1px 4px rgba(0,0,0,0.1);
    padding: 18px 23px;
    text-align: center;
    min-width: 200px;
}
.metric-title {
    font-size: 18px;
    font-weight: 600;
    color: #333;
}
.metric-value {
    font-size: 22px;
    font-weight: 700;
    margin-top: 5px;
    color: #000;
}
.small-note {
    text-align: center;
    color: #666;
    font-size: 13px;
    margin-top: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ===================== PATHS (use your saved models folder) =====================
# IMPORTANT: point this to the SAME output_dir where these files exist:
#   disc_light.pth, disc_scaler.pkl, score_lr.pkl, meta_clf.pkl
output_dir = r"C:\Users\Admin\OneDrive\Desktop\mp\results"

disc_model_path = os.path.join(output_dir, "disc_light.pth")
disc_scaler_path = os.path.join(output_dir, "disc_scaler.pkl")
lr_model_path = os.path.join(output_dir, "score_lr.pkl")
meta_model_path = os.path.join(output_dir, "meta_clf.pkl")

# ===================== MODELS =====================
class SmallDiscriminator(torch.nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(dim, 512),
            torch.nn.BatchNorm1d(512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(512, 128),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.fc(x)


@st.cache_resource
def load_models():
    # Match face model params from training script
    mtcnn = MTCNN(
        keep_all=False,
        device=DEVICE,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.7,
    )
    embedder = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

    # Load scalers + classical models
    disc_scaler = joblib.load(disc_scaler_path)
    lr_scaler, lr_clf = joblib.load(lr_model_path)
    meta_scaler, meta_clf, best_thresh = joblib.load(meta_model_path)

    # Load discriminator torch model
    disc = SmallDiscriminator(dim=disc_scaler.mean_.shape[0]).to(DEVICE)
    disc.load_state_dict(torch.load(disc_model_path, map_location=DEVICE))
    disc.eval()

    return mtcnn, embedder, disc, disc_scaler, lr_scaler, lr_clf, meta_scaler, meta_clf, float(best_thresh)


mtcnn, embedder, disc, disc_scaler, lr_scaler, lr_clf, meta_scaler, meta_clf, best_thresh = load_models()

# ===================== HELPERS =====================
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def get_frames(video_path, num_frames=FRAMES_PER_VIDEO):
    """
    Match training script frame sampling:
      - pick evenly spaced indices
      - iterate sequentially (faster than cap.set in a loop)
      - apply Laplacian sharpness filter
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    idxs = np.linspace(0, total - 1, num=num_frames, dtype=int)
    idx_set = set(idxs.tolist())

    frames = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in idx_set:
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(
                gray,
                (max(1, gray.shape[1] // 2), max(1, gray.shape[0] // 2)),
            )
            if cv2.Laplacian(small, cv2.CV_32F).var() > LAPLACIAN_VAR_THR:
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1

    cap.release()
    return frames


def get_video_embeddings(video_path, min_face_prob=MIN_FACE_PROB):
    """
    Match training script embedding extraction:
      - mtcnn(frame, return_prob=True) (single face)
      - embed with InceptionResnetV1
    """
    frames = get_frames(video_path)
    if not frames:
        return []

    embs = []
    for f in frames:
        try:
            face, prob = mtcnn(f, return_prob=True)
            if face is None:
                continue
            if prob is not None and float(prob) < min_face_prob:
                continue
            with torch.no_grad():
                emb = embedder(face.unsqueeze(0).to(DEVICE)).cpu().numpy().reshape(-1)
            embs.append(emb)
        except Exception:
            continue
    return embs


def build_video_feature_from_embs(embs):
    """
    Same feature layout as training script:
      mean emb (D) + std emb (D) + 8 scalar stats
    """
    embs = np.stack(embs, axis=0)
    mean_emb = np.mean(embs, axis=0)
    std_emb = np.std(embs, axis=0)

    norms = np.linalg.norm(embs, axis=1)
    mean_norm, std_norm = float(np.mean(norms)), float(np.std(norms))

    sims_to_mean = np.array([cosine(e, mean_emb) for e in embs], dtype=float)
    s_mean, s_std = float(np.mean(sims_to_mean)), float(np.std(sims_to_mean))
    s_min, s_max = float(np.min(sims_to_mean)), float(np.max(sims_to_mean))

    if embs.shape[0] > 1:
        sims = []
        for i in range(embs.shape[0]):
            for j in range(i + 1, embs.shape[0]):
                sims.append(cosine(embs[i], embs[j]))
        sims = np.array(sims, dtype=float)
        pair_mean, pair_std = float(np.mean(sims)), float(np.std(sims))
    else:
        pair_mean, pair_std = s_mean, 0.0

    feat = np.concatenate(
        [
            mean_emb,
            std_emb,
            np.array(
                [mean_norm, std_norm, s_mean, s_std, s_min, s_max, pair_mean, pair_std],
                dtype=float,
            ),
        ]
    )
    return feat


def internal_similarity_score(embs):
    """Mean cosine similarity of each embedding to the mean embedding (same as training script)."""
    if len(embs) < 2:
        return None
    mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
    sims = [cosine(e, mean_emb) for e in embs]
    return float(np.mean(sims))


# ===================== PREDICT (match training/eval logic) =====================
def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-x)))


def predict_video(video_path):
    embs = get_video_embeddings(video_path)
    if len(embs) < 2:
        return {"label": "UNCERTAIN", "disc_score": 0.0, "lr_score": 0.0, "combined_score": 0.0, "meta_prob": 0.0}

    feat_full = build_video_feature_from_embs(embs)
    scalar_stats = feat_full[-8:]

    # Discriminator score
    Xd = disc_scaler.transform(feat_full.reshape(1, -1))
    with torch.no_grad():
        logits = disc(torch.tensor(Xd, dtype=torch.float32).to(DEVICE)).cpu().numpy().reshape(-1)
    disc_score = sigmoid(float(logits[0]))

    # LR score
    s = internal_similarity_score(embs)
    if s is None:
        return {"label": "UNCERTAIN", "disc_score": disc_score, "lr_score": 0.0, "combined_score": 0.0, "meta_prob": 0.0}
    lr_score = float(lr_clf.predict_proba(lr_scaler.transform([[float(s)]]))[0][1])

    # Weighted fusion (0.7/0.3 as in your script)
    combined_score = float(DISC_W * disc_score + LR_W * lr_score)

    # Meta probability
    X_meta = np.concatenate([[disc_score, lr_score, combined_score], scalar_stats]).reshape(1, -1)
    X_meta_s = meta_scaler.transform(X_meta)
    meta_prob = float(meta_clf.predict_proba(X_meta_s)[0][1])

    # Margin-based decision (same idea as your evaluation script)
    if meta_prob >= best_thresh + UNCERTAINTY_MARGIN:
        label = "REAL"
    elif meta_prob <= best_thresh - UNCERTAINTY_MARGIN:
        label = "FAKE"
    else:
        label = "UNCERTAIN"

    return {
        "label": label,
        "disc_score": disc_score,
        "lr_score": lr_score,
        "combined_score": combined_score,
        "meta_prob": meta_prob,
    }


# ===================== STREAMLIT UI =====================
st.markdown("<div class='big-title'>🎭 DEEPFAKE DETECTION APP</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtext'>Upload a short face video to classify it as <b>REAL</b> or <b>FAKE</b> using your saved fused models</div>",
    unsafe_allow_html=True,
)

# Sidebar: show model decision settings (no dataset/eval results)
with st.sidebar:
    st.header("⚙️ Inference Settings")
    st.write(f"**Device:** `{DEVICE}`")
    st.write(f"**Frames per video:** `{FRAMES_PER_VIDEO}`")
    st.write(f"**Fusion weights:** Disc `{DISC_W}` / LR `{LR_W}`")
    st.write(f"**Meta threshold:** `{best_thresh:.4f}`")
    st.write(f"**Uncertainty margin:** `±{UNCERTAINTY_MARGIN:.2f}`")
    st.caption("These are loaded from your saved training outputs (meta_clf.pkl includes best_thresh).")

uploaded_video = st.file_uploader("Upload a video file (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"])

if uploaded_video is not None:
    temp_path = "temp_video.mp4"
    with open(temp_path, "wb") as f:
        f.write(uploaded_video.read())

    st.video(uploaded_video)

    with st.spinner("Analyzing video... ⏳"):
        result = predict_video(temp_path)

    st.subheader("🔍 Prediction Results")

    # Result box
    if result["label"] == "REAL":
        st.markdown("<div class='result-box result-real'>✅ This video is likely REAL</div>", unsafe_allow_html=True)
    elif result["label"] == "FAKE":
        st.markdown("<div class='result-box result-fake'>🚨 This video is likely a DEEPFAKE</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-box result-uncertain'>⚠️ UNCERTAIN (within margin around threshold)</div>", unsafe_allow_html=True)

    # Metric boxes
    st.markdown(
        f"""
<div class='metric-container'>
    <div class='metric-box'>
        <div class='metric-title'>Discriminator Score</div>
        <div class='metric-value'>{result['disc_score']:.3f}</div>
    </div>
    <div class='metric-box'>
        <div class='metric-title'>LR Similarity Score</div>
        <div class='metric-value'>{result['lr_score']:.3f}</div>
    </div>
    <div class='metric-box'>
        <div class='metric-title'>Weighted Fusion</div>
        <div class='metric-value'>{result['combined_score']:.3f}</div>
    </div>
    <div class='metric-box'>
        <div class='metric-title'>Meta Probability</div>
        <div class='metric-value'>{result['meta_prob']:.3f}</div>
    </div>
</div>
<div class='small-note'>
Decision uses Meta Probability vs threshold {best_thresh:.4f} with margin ±{UNCERTAINTY_MARGIN:.2f}.
</div>
""",
        unsafe_allow_html=True,
    )
else:
    st.info("Please upload a video file to start analysis.")
