import os
import cv2
import torch
import joblib
import random
import numpy as np
from tqdm import tqdm

from facenet_pytorch import MTCNN, InceptionResnetV1

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, accuracy_score, roc_curve, confusion_matrix,
    precision_recall_fscore_support, brier_score_loss
)

import matplotlib.pyplot as plt
import csv
import json

# ---------------- CONFIGURATION ----------------
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
FRAMES_PER_VIDEO = 12
BATCH_SIZE = 32

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Uncertainty margin used in your predict_video logic
UNCERTAINTY_MARGIN = 0.05

# ---------------- PATHS ----------------
dataset_root = r"C:\Users\D Srinivasacharya\Desktop\major_project\archive_balanced\train"
output_dir = r"C:\Users\D Srinivasacharya\Desktop\major_project\archive_balanced\models\results394"
os.makedirs(output_dir, exist_ok=True)

disc_model_path = os.path.join(output_dir, "disc_light.pth")
disc_scaler_path = os.path.join(output_dir, "disc_scaler.pkl")
lr_model_path = os.path.join(output_dir, "score_lr.pkl")
meta_model_path = os.path.join(output_dir, "meta_clf.pkl")

results_csv_path = os.path.join(output_dir, "results_test.csv")
metrics_json_path = os.path.join(output_dir, "metrics_test.json")

roc_plot_path = os.path.join(output_dir, "roc_curves.png")
calib_plot_path = os.path.join(output_dir, "calibration_meta.png")
hist_plot_path = os.path.join(output_dir, "score_histograms.png")
coverage_plot_path = os.path.join(output_dir, "coverage_vs_accuracy.png")

print("Using device:", DEVICE)

# ---------------- LOAD FACE MODELS ----------------
print("Loading MTCNN + ResNet models...")
mtcnn = MTCNN(keep_all=False, device=DEVICE, thresholds=[0.6, 0.7, 0.7], factor=0.7)
embedder = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

# ---------------- HELPERS ----------------
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

def set_torch_threads(n=1):
    try:
        torch.set_num_threads(n)
    except Exception:
        pass

set_torch_threads(1)

# ---------------- DISCRIMINATOR ----------------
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
            torch.nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.fc(x)

# ---------------- FRAME EXTRACTION ----------------
def get_frames(video, num_frames=FRAMES_PER_VIDEO):
    cap = cv2.VideoCapture(video)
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
            small = cv2.resize(gray, (max(1, gray.shape[1] // 2), max(1, gray.shape[0] // 2)))
            if cv2.Laplacian(small, cv2.CV_32F).var() > 25:
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1

    cap.release()
    return frames


def get_video_embeddings(video, min_face_prob=0.75):
    frames = get_frames(video)
    if not frames:
        return []
    embs = []
    for f in frames:
        try:
            face, prob = mtcnn(f, return_prob=True)
            if face is None or (prob is not None and prob < min_face_prob):
                continue
            with torch.no_grad():
                emb = embedder(face.unsqueeze(0).to(DEVICE)).cpu().numpy().reshape(-1)
            embs.append(emb)
        except Exception:
            continue
    return embs

def build_video_feature_from_embs(embs):
    """
    Build video feature:
      - mean emb (D)
      - std emb (D)
      - mean/std of L2 norms
      - sims-to-mean stats: mean/std/min/max
      - pairwise cosine mean/std
    """
    embs = np.stack(embs, axis=0)
    mean_emb = np.mean(embs, axis=0)
    std_emb = np.std(embs, axis=0)

    norms = np.linalg.norm(embs, axis=1)
    mean_norm, std_norm = float(np.mean(norms)), float(np.std(norms))

    sims_to_mean = np.array([cosine(e, mean_emb) for e in embs], dtype=float)
    s_mean, s_std, s_min, s_max = float(np.mean(sims_to_mean)), float(np.std(sims_to_mean)), float(np.min(sims_to_mean)), float(np.max(sims_to_mean))

    if embs.shape[0] > 1:
        sims = []
        for i in range(embs.shape[0]):
            for j in range(i + 1, embs.shape[0]):
                sims.append(cosine(embs[i], embs[j]))
        sims = np.array(sims, dtype=float)
        pair_mean, pair_std = float(np.mean(sims)), float(np.std(sims))
    else:
        pair_mean, pair_std = s_mean, 0.0

    feat = np.concatenate([
        mean_emb,
        std_emb,
        np.array([mean_norm, std_norm, s_mean, s_std, s_min, s_max, pair_mean, pair_std], dtype=float)
    ])
    return feat

def internal_similarity_score(embs):
    """Mean cosine similarity of each embedding to the mean embedding."""
    if len(embs) < 2:
        return None
    mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
    sims = [cosine(e, mean_emb) for e in embs]
    return float(np.mean(sims))

# ---------------- DATASET LISTING + GLOBAL SPLIT ----------------
def list_videos(dataset_root):
    real_path = os.path.join(dataset_root, 'Celeb-real')
    fake_path = os.path.join(dataset_root, 'Celeb-synthesis')

    real_videos = sorted([os.path.join(real_path, v) for v in os.listdir(real_path) if v.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))])
    fake_videos = sorted([os.path.join(fake_path, v) for v in os.listdir(fake_path) if v.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))])

    return real_videos, fake_videos

def global_split(real_videos, fake_videos, num_per_class=None, test_size=0.2, val_size=0.1):
    """
    Creates consistent video-level splits for all models.
    val_size is relative to full dataset (not to train).
    """
    if num_per_class:
        real_videos = real_videos[:num_per_class]
        fake_videos = fake_videos[:num_per_class]

    n = min(len(real_videos), len(fake_videos))
    if len(real_videos) != len(fake_videos):
        real_videos = random.sample(real_videos, n)
        fake_videos = random.sample(fake_videos, n)

    # First split into train+val and test
    real_trv, real_test = train_test_split(real_videos, test_size=test_size, random_state=SEED)
    fake_trv, fake_test = train_test_split(fake_videos, test_size=test_size, random_state=SEED)

    # Then split train+val into train and val
    # val fraction relative to trv set:
    val_frac_of_trv = val_size / (1.0 - test_size)
    real_train, real_val = train_test_split(real_trv, test_size=val_frac_of_trv, random_state=SEED)
    fake_train, fake_val = train_test_split(fake_trv, test_size=val_frac_of_trv, random_state=SEED)

    splits = {
        "train": (real_train, fake_train),
        "val": (real_val, fake_val),
        "test": (real_test, fake_test)
    }
    return splits

# ---------------- TRAIN DISCRIMINATOR (USES TRAIN SPLIT ONLY) ----------------
def train_discriminator_from_lists(real_train, fake_train, epochs=20, patience=4):
    X, y = [], []

    print("\n[DISC] Gathering per-video features for discriminator training...")
    for vids, label in [(real_train, 1.0), (fake_train, 0.0)]:
        for v in tqdm(vids):
            embs = get_video_embeddings(v)
            if len(embs) < 2:
                continue
            feat = build_video_feature_from_embs(embs)
            X.append(feat)
            y.append(label)

    X, y = np.array(X), np.array(y)
    if len(X) < 10:
        raise RuntimeError("[DISC] Not enough training samples collected.")

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    model = SmallDiscriminator(dim=Xs.shape[1]).to(DEVICE)

    pos_count = float(np.sum(y == 1.0))
    neg_count = float(np.sum(y == 0.0))
    pos_weight = torch.tensor([neg_count / (pos_count + 1e-8)]).to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    Xtr, Xval, ytr, yval = train_test_split(Xs, y, test_size=0.2, stratify=y, random_state=SEED)
    train_ds = torch.utils.data.TensorDataset(
        torch.tensor(Xtr, dtype=torch.float32),
        torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    )
    loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    best_auc = 0.0
    best_epoch = -1

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        total_loss /= max(1, len(loader.dataset))

        model.eval()
        with torch.no_grad():
            Xval_t = torch.tensor(Xval, dtype=torch.float32).to(DEVICE)
            logits = model(Xval_t).cpu().numpy().reshape(-1)
            probs = 1 / (1 + np.exp(-logits))

        auc = roc_auc_score(yval, probs)
        acc = accuracy_score(yval, (probs > 0.5).astype(int))
        print(f"[DISC] Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f} | AUC: {auc:.4f} | ACC: {acc:.4f}")

        if auc > best_auc + 1e-4:
            best_auc = auc
            best_epoch = epoch
            torch.save(model.state_dict(), disc_model_path)
            joblib.dump(scaler, disc_scaler_path)
            print("[DISC] Saved best discriminator model")

        if (epoch - best_epoch) >= patience and best_epoch != -1:
            print("[DISC] Early stopping triggered.")
            break

    return best_auc

# ---------------- TRAIN LR (USES TRAIN SPLIT ONLY) ----------------
def train_lr_from_lists(real_train, fake_train):
    X, y = [], []
    print("\n[LR] Extracting internal similarities for LR training...")
    for vids, label in [(real_train, 1), (fake_train, 0)]:
        for v in tqdm(vids):
            embs = get_video_embeddings(v)
            s = internal_similarity_score(embs)
            if s is not None:
                X.append([s])
                y.append(label)

    X, y = np.array(X), np.array(y)
    if len(X) < 10:
        raise RuntimeError("[LR] Not enough LR samples collected.")

    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=300, class_weight='balanced').fit(scaler.transform(Xtr), ytr)

    preds = clf.predict_proba(scaler.transform(Xval))[:, 1]
    auc = roc_auc_score(yval, preds)
    acc = accuracy_score(yval, (preds > 0.5).astype(int))
    print(f"[LR] Val AUC: {auc:.4f} | Val ACC: {acc:.4f}")

    scaler_final = StandardScaler().fit(X)
    clf_final = LogisticRegression(max_iter=300, class_weight='balanced').fit(scaler_final.transform(X), y)
    joblib.dump((scaler_final, clf_final), lr_model_path)
    print("[LR] LR model saved")
    return auc

# ---------------- SCORE FUNCTIONS FOR EACH MODEL (PER VIDEO) ----------------
# ---------------- FAST: SCORE ALL MODELS WITH ONE EMBEDDING PASS ----------------
def score_all_for_video(video_path, disc, disc_scaler, lr_scaler, lr_clf, scaler_meta, meta_clf):
    embs = get_video_embeddings(video_path)
    if len(embs) < 2:
        return None  # can't score fairly

    # build full feature ONCE
    feat_full = build_video_feature_from_embs(embs)
    scalar_stats = feat_full[-8:]

    # discriminator score
    Xd = disc_scaler.transform(feat_full.reshape(1, -1))
    with torch.no_grad():
        logits = disc(torch.tensor(Xd, dtype=torch.float32).to(DEVICE)).cpu().numpy().reshape(-1)
    disc_score = float(1.0 / (1.0 + np.exp(-logits[0])))

    # LR score
    s = internal_similarity_score(embs)
    if s is None:
        return None
    lr_score = float(lr_clf.predict_proba(lr_scaler.transform([[s]]))[0][1])

    # weighted fusion
    comb_score = float(0.7 * disc_score + 0.3 * lr_score)

    # meta prob
    xmeta = np.concatenate([[disc_score, lr_score, comb_score], scalar_stats]).reshape(1, -1)
    xmeta_s = scaler_meta.transform(xmeta)
    meta_prob = float(meta_clf.predict_proba(xmeta_s)[0][1])

    return disc_score, lr_score, comb_score, meta_prob


# ---------------- TRAIN META (USES TRAIN SPLIT; THRESHOLD TUNED ON VAL SPLIT) ----------------
def train_meta_from_lists(real_train, fake_train, real_val, fake_val):
    disc_scaler = joblib.load(disc_scaler_path)
    lr_scaler, lr_clf = joblib.load(lr_model_path)

    disc = SmallDiscriminator(dim=disc_scaler.mean_.shape[0]).to(DEVICE)
    disc.load_state_dict(torch.load(disc_model_path, map_location=DEVICE))
    disc.eval()

    # Build meta TRAIN data
    X_meta, y_meta = [], []
    print("\n[META] Building meta training data...")
    for vids, label in [(real_train, 1), (fake_train, 0)]:
        for v in tqdm(vids):
            embs = get_video_embeddings(v)
            if len(embs) < 2:
                continue

            feat_full = build_video_feature_from_embs(embs)
            Xd = disc_scaler.transform(feat_full.reshape(1, -1))
            with torch.no_grad():
                logits = disc(torch.tensor(Xd, dtype=torch.float32).to(DEVICE)).cpu().numpy().reshape(-1)
            disc_score = float((1.0 / (1.0 + np.exp(-logits)))[0])
            s = internal_similarity_score(embs)
            if s is None:
                continue
            lr_pred = float(lr_clf.predict_proba(lr_scaler.transform([[s]]))[0][1])

            combined = 0.7 * disc_score + 0.3 * lr_pred
            scalar_stats = feat_full[-8:]
            xmeta = np.concatenate([[disc_score, lr_pred, combined], scalar_stats])
            X_meta.append(xmeta)
            y_meta.append(label)

    X_meta, y_meta = np.array(X_meta), np.array(y_meta)
    if len(X_meta) < 10:
        raise RuntimeError("[META] Not enough meta samples.")

    X_tr, X_val_internal, y_tr, y_val_internal = train_test_split(
        X_meta, y_meta, test_size=0.2, stratify=y_meta, random_state=SEED
    )
    scaler_meta = StandardScaler().fit(X_tr)
    X_tr_s, X_val_s = scaler_meta.transform(X_tr), scaler_meta.transform(X_val_internal)

    base_clf = LogisticRegression(max_iter=600, class_weight='balanced')
    meta_clf = CalibratedClassifierCV(base_clf, cv=5).fit(X_tr_s, y_tr)

    # --- Now tune threshold on the *GLOBAL VALIDATION SPLIT* (real_val/fake_val) ---
    val_probs, val_labels = [], []
    print("\n[META] Tuning threshold on GLOBAL validation split...")
    for vids, label in [(real_val, 1), (fake_val, 0)]:
        for v in tqdm(vids):
            # compute scores for meta inputs
            embs = get_video_embeddings(v)
            if len(embs) < 2:
                continue
            feat_full = build_video_feature_from_embs(embs)
            Xd = disc_scaler.transform(feat_full.reshape(1, -1))
            with torch.no_grad():
                logits = disc(torch.tensor(Xd, dtype=torch.float32).to(DEVICE)).cpu().numpy().reshape(-1)
            disc_score = float((1.0 / (1.0 + np.exp(-logits)))[0])
            s = internal_similarity_score(embs)
            if s is None:
                continue
            lr_pred = float(lr_clf.predict_proba(lr_scaler.transform([[s]]))[0][1])

            combined = 0.7 * disc_score + 0.3 * lr_pred
            scalar_stats = feat_full[-8:]
            xmeta = np.concatenate([[disc_score, lr_pred, combined], scalar_stats]).reshape(1, -1)
            xmeta_s = scaler_meta.transform(xmeta)
            prob = float(meta_clf.predict_proba(xmeta_s)[0][1])

            val_probs.append(prob)
            val_labels.append(label)

    val_probs = np.array(val_probs, dtype=float)
    val_labels = np.array(val_labels, dtype=int)
    if len(val_probs) < 10:
        raise RuntimeError("[META] Not enough validation samples for threshold tuning.")

    fpr, tpr, thr = roc_curve(val_labels, val_probs)
    youden = tpr - fpr
    best_thresh = float(thr[np.argmax(youden)])
    print(f"[META] Best threshold (Youden J, on GLOBAL val): {best_thresh:.4f}")

    joblib.dump((scaler_meta, meta_clf, best_thresh), meta_model_path)
    print("[META] Meta model saved.")
    return best_thresh

# ---------------- PAPER METRICS ----------------
def compute_eer(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    eer_thr = thr[idx]
    return float(eer), float(eer_thr)

def tpr_at_fpr(y_true, y_prob, target_fpr=0.01):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    mask = fpr <= target_fpr
    if not np.any(mask):
        return 0.0
    return float(np.max(tpr[mask]))

def youden_threshold(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thr[np.argmax(j)])

def classify_with_margin(prob, thr, margin=UNCERTAINTY_MARGIN):
    if prob >= thr + margin:
        return 1  # REAL
    if prob <= thr - margin:
        return 0  # FAKE
    return -1     # UNCERTAIN

def coverage_and_accuracy(y_true, y_prob, thr, margin):
    preds = np.array([classify_with_margin(p, thr, margin) for p in y_prob], dtype=int)
    covered = preds != -1
    coverage = float(np.mean(covered)) if len(preds) else 0.0
    if np.any(covered):
        acc_cov = float(np.mean(preds[covered] == y_true[covered]))
    else:
        acc_cov = 0.0
    return coverage, acc_cov

def compute_metrics(y_true, y_prob, thr, margin=None):
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob, dtype=float)

    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pred_bin = (y_prob >= thr).astype(int)
    acc = float(accuracy_score(y_true, pred_bin))

    # Treat FAKE as positive class for PRF if you want; here we report F1 for FAKE (label 0)
    # We'll compute PRF for both labels and return fake metrics separately.
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, pred_bin, labels=[0,1], zero_division=0)
    # index 0 corresponds to label 0 (FAKE), index 1 label 1 (REAL)
    fake_precision, fake_recall, fake_f1 = float(pr[0]), float(rc[0]), float(f1[0])

    eer, eer_thr = compute_eer(y_true, y_prob)
    tpr_1 = tpr_at_fpr(y_true, y_prob, 0.01)
    tpr_5 = tpr_at_fpr(y_true, y_prob, 0.05)

    out = {
        "AUC": auc,
        "ACC": acc,
        "FAKE_precision": fake_precision,
        "FAKE_recall": fake_recall,
        "FAKE_F1": fake_f1,
        "EER": float(eer),
        "EER_thr": float(eer_thr),
        "TPR@FPR=1%": float(tpr_1),
        "TPR@FPR=5%": float(tpr_5),
        "threshold_used": float(thr),
    }

    if margin is not None:
        cov, acc_cov = coverage_and_accuracy(y_true, y_prob, thr, margin)
        out["coverage"] = float(cov)
        out["accuracy_on_covered"] = float(acc_cov)

    return out

# ---------------- EVALUATION PIPELINE ----------------
def evaluate_on_lists(real_list, fake_list):
    disc_scaler = joblib.load(disc_scaler_path)
    lr_scaler, lr_clf = joblib.load(lr_model_path)
    scaler_meta, meta_clf, meta_thr = joblib.load(meta_model_path)

    disc = SmallDiscriminator(dim=disc_scaler.mean_.shape[0]).to(DEVICE)
    disc.load_state_dict(torch.load(disc_model_path, map_location=DEVICE))
    disc.eval()

    rows = []
    print("\n[SCORING] Scoring videos (single-pass embeddings)...")
    for vids, label in [(real_list, 1), (fake_list, 0)]:
        for v in tqdm(vids):
            out = score_all_for_video(v, disc, disc_scaler, lr_scaler, lr_clf, scaler_meta, meta_clf)
            if out is None:
                rows.append({"video": v, "y_true": label, "disc_score": None, "lr_score": None,
                             "combined_score": None, "meta_prob": None})
                continue

            disc_score, lr_score, comb_score, meta_prob = out
            rows.append({
                "video": v,
                "y_true": label,
                "disc_score": disc_score,
                "lr_score": lr_score,
                "combined_score": comb_score,
                "meta_prob": meta_prob
            })

    def get_xy(key):
        ys, ps = [], []
        for r in rows:
            if r[key] is None:
                continue
            ys.append(int(r["y_true"]))
            ps.append(float(r[key]))
        return np.array(ys, dtype=int), np.array(ps, dtype=float)

    return rows, get_xy("disc_score"), get_xy("lr_score"), get_xy("combined_score"), get_xy("meta_prob")

# ---------------- PLOTS ----------------
def plot_roc_curves(curves, save_path):
    """
    curves: list of tuples (name, y_true, y_prob)
    """
    plt.figure()
    for name, y, p in curves:
        if len(p) < 5 or len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y,p):.3f})")
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curves (Test Set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_meta_calibration(y_true, y_prob, save_path, bins=10):
    """
    Simple reliability diagram without seaborn.
    """
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob, dtype=float)

    # binning
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_ids = np.digitize(y_prob, edges) - 1
    bin_ids = np.clip(bin_ids, 0, bins - 1)

    bin_conf = []
    bin_acc = []
    for b in range(bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        bin_conf.append(np.mean(y_prob[mask]))
        bin_acc.append(np.mean(y_true[mask]))

    plt.figure()
    plt.plot([0,1], [0,1], linestyle='--')
    plt.scatter(bin_conf, bin_acc)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Empirical fraction REAL")
    plt.title("Meta Calibration (Reliability)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_histograms(scores, save_path):
    """
    scores: dict name -> (y_true, y_prob)
    """
    plt.figure(figsize=(10, 7))
    n = len(scores)
    i = 1
    for name, (y, p) in scores.items():
        if len(p) < 5:
            continue
        plt.subplot(n, 1, i)
        i += 1
        y = np.array(y, dtype=int)
        p = np.array(p, dtype=float)
        plt.hist(p[y == 1], bins=25, alpha=0.7, density=True)
        plt.hist(p[y == 0], bins=25, alpha=0.7, density=True)
        plt.title(f"{name}: score distribution (REAL vs FAKE)")
        plt.ylabel("Density")
    plt.xlabel("Score")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_coverage_curve(y_true, y_prob, thr, save_path):
    margins = np.linspace(0.0, 0.20, 21)
    covs, accs = [], []
    for m in margins:
        cov, acc_cov = coverage_and_accuracy(y_true, y_prob, thr, m)
        covs.append(cov)
        accs.append(acc_cov)

    plt.figure()
    plt.plot(covs, accs, marker='o')
    plt.xlabel("Coverage (fraction non-UNCERTAIN)")
    plt.ylabel("Accuracy on covered")
    plt.title("Coverage vs Accuracy (Meta, varying uncertainty margin)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# ---------------- DISAGREEMENT ANALYSIS ----------------
def disagreement_analysis(y_true, disc_prob, lr_prob, disc_thr, lr_thr):
    """
    Compare accuracy when models agree vs disagree.
    Agreement defined by their binary predictions (>=thr).
    """
    y_true = np.array(y_true, dtype=int)
    disc_pred = (np.array(disc_prob) >= disc_thr).astype(int)
    lr_pred = (np.array(lr_prob) >= lr_thr).astype(int)

    agree = disc_pred == lr_pred
    disagree = ~agree

    out = {
        "agree_count": int(np.sum(agree)),
        "disagree_count": int(np.sum(disagree)),
        "disc_acc_agree": float(np.mean(disc_pred[agree] == y_true[agree])) if np.any(agree) else None,
        "lr_acc_agree": float(np.mean(lr_pred[agree] == y_true[agree])) if np.any(agree) else None,
        "disc_acc_disagree": float(np.mean(disc_pred[disagree] == y_true[disagree])) if np.any(disagree) else None,
        "lr_acc_disagree": float(np.mean(lr_pred[disagree] == y_true[disagree])) if np.any(disagree) else None,
    }
    return out

# ---------------- MAIN ----------------
if __name__ == "__main__":
    # 1) Load videos + create a consistent global split
    real_videos, fake_videos = list_videos(dataset_root)

    # Adjust num_per_class for faster runs if needed (paper: use full if possible)
    NUM_PER_CLASS = 400  # set None to use all balanced by min class
    splits = global_split(real_videos, fake_videos, num_per_class=NUM_PER_CLASS, test_size=0.2, val_size=0.1)

    real_train, fake_train = splits["train"]
    real_val, fake_val = splits["val"]
    real_test, fake_test = splits["test"]

    print("\n===== GLOBAL SPLIT COUNTS =====")
    print("Train:", len(real_train), "real |", len(fake_train), "fake")
    print("Val:  ", len(real_val), "real |", len(fake_val), "fake")
    print("Test: ", len(real_test), "real |", len(fake_test), "fake")

    # 2) Train discriminator + LR on TRAIN split only
    disc_auc_train = train_discriminator_from_lists(real_train, fake_train, epochs=20, patience=4)
    lr_auc_train = train_lr_from_lists(real_train, fake_train)

    # 3) Train meta on TRAIN; tune threshold on VAL
    meta_thr = train_meta_from_lists(real_train, fake_train, real_val, fake_val)

    # 4) Evaluate on TEST: compute raw scores per model
    rows, disc_pack, lr_pack, comb_pack, meta_pack = evaluate_on_lists(real_test, fake_test)

    y_disc, p_disc = disc_pack
    y_lr, p_lr = lr_pack
    y_comb, p_comb = comb_pack
    y_meta, p_meta = meta_pack

    # 5) Choose thresholds on VAL for Disc/LR/Combined (paper-friendly)
    #    We'll compute these thresholds by scoring VAL too (quick + consistent).
    print("\n[VAL] Scoring validation set to choose thresholds for Disc/LR/Combined...")
    val_rows, val_disc_pack, val_lr_pack, val_comb_pack, val_meta_pack = evaluate_on_lists(real_val, fake_val)
    y_disc_val, p_disc_val = val_disc_pack
    y_lr_val, p_lr_val = val_lr_pack
    y_comb_val, p_comb_val = val_comb_pack
    # meta threshold already tuned in training (meta_thr)

    disc_thr = youden_threshold(y_disc_val, p_disc_val) if len(p_disc_val) >= 10 else 0.5
    lr_thr = youden_threshold(y_lr_val, p_lr_val) if len(p_lr_val) >= 10 else 0.5
    comb_thr = youden_threshold(y_comb_val, p_comb_val) if len(p_comb_val) >= 10 else 0.5

    # 6) Compute metrics for each model on TEST using VAL-chosen thresholds
    metrics = {}

    if len(p_lr) >= 10:
        metrics["LR_only"] = compute_metrics(y_lr, p_lr, lr_thr, margin=UNCERTAINTY_MARGIN)
    else:
        metrics["LR_only"] = {"error": "Not enough LR scores on test."}

    if len(p_disc) >= 10:
        metrics["Discriminator_only"] = compute_metrics(y_disc, p_disc, disc_thr, margin=UNCERTAINTY_MARGIN)
    else:
        metrics["Discriminator_only"] = {"error": "Not enough disc scores on test."}

    if len(p_comb) >= 10:
        metrics["Weighted_fusion"] = compute_metrics(y_comb, p_comb, comb_thr, margin=UNCERTAINTY_MARGIN)
    else:
        metrics["Weighted_fusion"] = {"error": "Not enough combined scores on test."}

    if len(p_meta) >= 10:
        m = compute_metrics(y_meta, p_meta, meta_thr, margin=UNCERTAINTY_MARGIN)
        m["Brier"] = float(brier_score_loss(y_meta, p_meta))
        metrics["Meta_classifier_ours"] = m
    else:
        metrics["Meta_classifier_ours"] = {"error": "Not enough meta scores on test."}

    # 7) Disagreement analysis (on common subset where both disc+lr exist)
    #    Find intersection by using combined scores subset (requires both disc+lr).
    if len(p_comb) >= 10:
        # Here, y_comb corresponds to rows where both disc and lr exist, so use it for disagreement.
        # Need corresponding disc/lr probs on that same subset.
        # We rebuild subset arrays aligned from rows:
        y_common = []
        disc_common = []
        lr_common = []
        meta_common = []
        for r in rows:
            if r["combined_score"] is None:
                continue
            y_common.append(int(r["y_true"]))
            disc_common.append(float(r["disc_score"]))
            lr_common.append(float(r["lr_score"]))
            if r["meta_prob"] is not None:
                meta_common.append(float(r["meta_prob"]))

        y_common = np.array(y_common, dtype=int)
        disc_common = np.array(disc_common, dtype=float)
        lr_common = np.array(lr_common, dtype=float)

        disag = disagreement_analysis(y_common, disc_common, lr_common, disc_thr, lr_thr)
        metrics["Disagreement_analysis_disc_vs_lr"] = disag

    # 8) Save per-video CSV for paper appendix
    print("\nSaving per-video TEST results to:", results_csv_path)
    with open(results_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "y_true", "disc_score", "lr_score", "combined_score", "meta_prob"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # 9) Save metrics JSON
    print("Saving TEST metrics to:", metrics_json_path)
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # 10) Print Ablation Table (paper-ready)
    def rowfmt(name, d):
        if "error" in d:
            return f"{name:22s} | ERROR: {d['error']}"
        return (f"{name:22s} | AUC {d['AUC']:.3f} | ACC {d['ACC']:.3f} | "
                f"F1(Fake) {d['FAKE_F1']:.3f} | EER {d['EER']:.3f} | "
                f"TPR@1% {d['TPR@FPR=1%']:.3f} | TPR@5% {d['TPR@FPR=5%']:.3f} | "
                f"Cov {d.get('coverage', 0.0):.3f} | Acc@Cov {d.get('accuracy_on_covered', 0.0):.3f}")

    print("\n===== ABLATION RESULTS (TEST) =====")
    print(rowfmt("LR_only", metrics["LR_only"]))
    print(rowfmt("Discriminator_only", metrics["Discriminator_only"]))
    print(rowfmt("Weighted_fusion", metrics["Weighted_fusion"]))
    print(rowfmt("Meta_classifier_ours", metrics["Meta_classifier_ours"]))

    # 11) Plots (ROC, calibration, histograms, coverage curve)
    print("\nSaving plots to:", output_dir)
    curves = []
    if len(p_lr) >= 10:   curves.append(("LR", y_lr, p_lr))
    if len(p_disc) >= 10: curves.append(("Disc", y_disc, p_disc))
    if len(p_comb) >= 10: curves.append(("Combined", y_comb, p_comb))
    if len(p_meta) >= 10: curves.append(("Meta", y_meta, p_meta))
    if len(curves) >= 1:
        plot_roc_curves(curves, roc_plot_path)

    if len(p_meta) >= 10:
        plot_meta_calibration(y_meta, p_meta, calib_plot_path)
        plot_coverage_curve(y_meta, p_meta, meta_thr, coverage_plot_path)

    plot_histograms(
        {
            "Discriminator": (y_disc, p_disc),
            "LR": (y_lr, p_lr),
            "Meta": (y_meta, p_meta)
        },
        hist_plot_path
    )

    print("\nDone ✅")
    print("Files created:")
    print(" -", results_csv_path)
    print(" -", metrics_json_path)
    print(" -", roc_plot_path)
    print(" -", calib_plot_path)
    print(" -", hist_plot_path)
    print(" -", coverage_plot_path)