"""
ISL Sign Language Classifier  v6.0  — Sentence + Word Edition
==============================================================
SUPPORTS TWO MODES:
  • Word/Sign mode   — single gesture from photos (like before)
  • Sentence mode    — full sentence from video temporal sequences

DATASET STRUCTURE (two separate folders):
  word_dataset/              ← your existing word photos
    HELP/
      img1.jpg ...
    YOU/
      img1.jpg ...

  sentence_dataset/          ← new sentence videos + frames
    are_you_free_today/
      1/                     ← Frames_Sentence_Level subfolder style
        are you free today 01.jpg
        are you free today 02.jpg
        ...
      video.mp4              ← optional raw video
    bring_water_for_me/
      1/
        ...

HOW VIDEO/SENTENCE RECOGNITION WORKS:
  Each sentence is a SEQUENCE of hand poses over time.
  We extract landmarks from every frame, then summarise the
  motion as a fixed-length "temporal feature vector" using:
    • Mean pose across the sequence
    • Std deviation (how much the hands moved)
    • Start / middle / end pose snapshots
    • Velocity (frame-to-frame change)
  This lets a standard classifier recognise full sentences
  WITHOUT needing a GPU or LSTM — runs on any Mac/PC.

INSTALL:
    pip3 install opencv-python mediapipe numpy scikit-learn

RUN:
    # Train on both word + sentence datasets
    python3 isl_classifier.py --word-dataset ./dataset \
                               --sentence-dataset ./sentence_dataset

    # Extract frames from videos into sentence_dataset first
    python3 isl_classifier.py --extract-videos ./Videos_Sentence_Level \
                               --sentence-dataset ./sentence_dataset

    # Force retrain
    python3 isl_classifier.py --retrain

    # Detection mode only (load existing model)
    python3 isl_classifier.py

KEYS (detection):
    Q      = quit
    S      = snapshot
    +/-    = confidence threshold
    M      = toggle Word / Sentence mode display
    C      = collect new word photos

TERMINAL: type  exit + Enter  to quit
"""

import cv2
import mediapipe as mp
import numpy as np
import os, sys, time, threading, argparse, pickle, csv, hashlib, shutil
from pathlib import Path
from datetime import datetime
from collections import Counter, deque

# ── Terminal exit ─────────────────────────────────────────────────────────────
_exit_flag = threading.Event()
def _listen():
    print("[Terminal] Type  exit + Enter  to quit.\n")
    while not _exit_flag.is_set():
        try:
            if input().strip().lower() == "exit":
                _exit_flag.set()
        except EOFError:
            break
threading.Thread(target=_listen, daemon=True).start()

# ── scikit-learn ──────────────────────────────────────────────────────────────
from sklearn.neural_network  import MLPClassifier
from sklearn.ensemble        import ExtraTreesClassifier, RandomForestClassifier
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.metrics         import confusion_matrix

# ── MediaPipe ────────────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS   = {".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV"}

FEAT_DIM      = 115   # per-hand feature size
BOTH_DIM      = 230   # 2 × FEAT_DIM  (both hands combined)
SEQ_FEAT_DIM  = 230 * 6  # temporal summary: mean+std+start+mid+end+velocity = 1380


# =============================================================================
# FEATURE EXTRACTION  (per frame)
# =============================================================================

def hand_to_feature(lm) -> np.ndarray:
    """115-dim feature from one hand: 63 XYZ + 10 tip-distances + 42 angles."""
    pts  = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float64)
    pts -= pts[0]
    pts /= (np.linalg.norm(pts[9]) + 1e-6)

    base  = pts.flatten()   # 63

    tips  = [4, 8, 12, 16, 20]
    dists = np.array([np.linalg.norm(pts[tips[i]] - pts[tips[j]])
                      for i in range(5) for j in range(i+1, 5)])   # 10

    chains = [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],
              [0,13,14,15,16],[0,17,18,19,20],[5,9,13,17]]
    angle_vals = []
    for chain in chains:
        for i in range(len(chain)-2):
            a,b,c = pts[chain[i]], pts[chain[i+1]], pts[chain[i+2]]
            v1,v2 = a-b, c-b
            cos_v = np.dot(v1,v2) / (np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9)
            angle_vals.append(float(np.clip(cos_v,-1,1)))

    anchors = [0,5,9,13,17]
    for anchor in anchors:
        for tip in tips:
            angle_vals.append(float(np.linalg.norm(pts[tip]-pts[anchor])))

    angles = np.array(angle_vals[:42], dtype=np.float64)

    feat = np.concatenate([base, dists, angles])
    feat = feat[:FEAT_DIM] if len(feat) >= FEAT_DIM \
           else np.pad(feat, (0, FEAT_DIM - len(feat)))
    return feat.astype(np.float64)


def frame_feature(lm_list) -> np.ndarray:
    """230-dim feature from a single frame (both hands)."""
    f1 = hand_to_feature(lm_list[0]) if len(lm_list) > 0 else np.zeros(FEAT_DIM)
    f2 = hand_to_feature(lm_list[1]) if len(lm_list) > 1 else np.zeros(FEAT_DIM)
    return np.concatenate([f1, f2]).astype(np.float64)   # 230


# =============================================================================
# TEMPORAL FEATURE  (for sentence sequences)
# =============================================================================

def sequence_to_feature(frames_feat: np.ndarray) -> np.ndarray:
    """
    Convert a variable-length sequence of frame features (N × 230)
    into a fixed-length 1380-dim temporal summary vector:
      230 = mean pose
      230 = std  pose  (how much hands moved)
      230 = start pose (first frame)
      230 = mid   pose (middle frame)
      230 = end   pose (last frame)
      230 = mean velocity (frame-to-frame change)
    Total = 1380
    """
    if len(frames_feat) == 0:
        return np.zeros(SEQ_FEAT_DIM)

    seq = np.array(frames_feat, dtype=np.float64)   # (N, 230)

    mean_pose  = seq.mean(axis=0)
    std_pose   = seq.std(axis=0)
    start_pose = seq[0]
    mid_pose   = seq[len(seq)//2]
    end_pose   = seq[-1]

    if len(seq) > 1:
        velocity = np.abs(np.diff(seq, axis=0)).mean(axis=0)
    else:
        velocity = np.zeros(BOTH_DIM)

    return np.concatenate([mean_pose, std_pose, start_pose,
                           mid_pose,  end_pose, velocity])   # 1380


# =============================================================================
# AUGMENTATION
# =============================================================================

def augment_frame(feat: np.ndarray, n: int = 9) -> list:
    """Augment a single-frame (230-dim) feature."""
    feat = np.asarray(feat, dtype=np.float64).flatten()
    out  = [feat.copy()]
    for i in range(n):
        a  = feat.copy()
        a += np.random.normal(0, 0.008 + (i%5)*0.004, len(a))
        if i % 3 == 0:
            s = np.random.uniform(0.90, 1.10)
            a[:63]    *= s
            a[115:178] *= s
        if i % 5 == 0:
            a *= np.random.binomial(1, 0.97, len(a)).astype(np.float64)
        out.append(a.flatten())
    return out


def augment_sequence(seq_feat: np.ndarray, n: int = 4) -> list:
    """Augment a temporal sequence feature (1380-dim)."""
    feat = np.asarray(seq_feat, dtype=np.float64).flatten()
    out  = [feat.copy()]
    for i in range(n):
        a  = feat.copy()
        a += np.random.normal(0, 0.006 + i*0.002, len(a))
        s  = np.random.uniform(0.93, 1.07)
        a *= s
        out.append(a.flatten())
    return out


# =============================================================================
# VIDEO FRAME EXTRACTOR
# =============================================================================

def extract_frames_from_video(video_path: Path, out_dir: Path,
                               max_frames: int = 60) -> int:
    """
    Extract up to max_frames evenly-spaced frames from a video.
    Saves as JPGs into out_dir. Returns number of frames saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [WARN] Cannot open video: {video_path.name}")
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release(); return 0

    step    = max(1, total // max_frames)
    saved   = 0
    frame_i = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        if frame_i % step == 0 and saved < max_frames:
            fname = out_dir / f"frame_{saved:04d}.jpg"
            cv2.imwrite(str(fname), frame)
            saved += 1
        frame_i += 1

    cap.release()
    return saved


def extract_all_videos(videos_root: str, sentence_dataset: str,
                        max_frames: int = 60):
    """
    Walk Videos_Sentence_Level folder structure and extract frames.
    Handles both flat (video directly in sentence folder) and
    nested (sentence/1/video.mp4) structures.
    """
    src  = Path(videos_root)
    dst  = Path(sentence_dataset)
    dst.mkdir(parents=True, exist_ok=True)

    total_extracted = 0
    for sent_dir in sorted(src.iterdir()):
        if not sent_dir.is_dir(): continue
        label = sent_dir.name.lower().replace(" ", "_")
        print(f"\n  Processing: {sent_dir.name}")

        # Find all videos recursively
        videos = list(sent_dir.rglob("*.mp4")) + \
                 list(sent_dir.rglob("*.MP4")) + \
                 list(sent_dir.rglob("*.mov")) + \
                 list(sent_dir.rglob("*.MOV")) + \
                 list(sent_dir.rglob("*.avi"))

        if not videos:
            print(f"    No videos found, skipping.")
            continue

        out_dir = dst / label
        n = 0
        for vid in sorted(videos):
            n += extract_frames_from_video(vid, out_dir, max_frames)
        print(f"    {len(videos)} videos → {n} frames saved to {out_dir}")
        total_extracted += n

    print(f"\n[Extract] Done. {total_extracted} total frames extracted to '{sentence_dataset}'\n")


# =============================================================================
# DATASET FINGERPRINT
# =============================================================================

def fingerprint_dir(d: str) -> str:
    h = hashlib.md5()
    if not os.path.isdir(d): return ""
    for cls in sorted(Path(d).iterdir()):
        if not cls.is_dir() or cls.name.startswith("."): continue
        h.update(cls.name.encode())
        for f in sorted(cls.rglob("*")):
            if f.suffix.lower() in IMG_EXTS:
                h.update(f.name.encode())
                h.update(str(f.stat().st_size).encode())
    return h.hexdigest()

def needs_retrain(word_ds, sent_ds, model_path):
    if not os.path.exists(model_path): return True
    fp = model_path + ".fp"
    if not os.path.exists(fp): return True
    saved = open(fp).read().strip()
    current = fingerprint_dir(word_ds) + "|" + fingerprint_dir(sent_ds)
    if saved != current:
        print("[Dataset] Changes detected → retraining ...")
        return True
    return False

def save_fp(word_ds, sent_ds, model_path):
    with open(model_path + ".fp", "w") as f:
        f.write(fingerprint_dir(word_ds) + "|" + fingerprint_dir(sent_ds))


# =============================================================================
# BUILD WORD DATASET  (existing photo-based)
# =============================================================================

def build_word_dataset(word_dir: str):
    classes = sorted([d for d in Path(word_dir).iterdir()
                      if d.is_dir() and not d.name.startswith(".")])
    if not classes:
        print(f"[Word] No classes in '{word_dir}'")
        return [], []

    print(f"\n[Word Dataset] {len(classes)} classes in '{word_dir}'")
    X_list, y_list = [], []

    with mp_hands.Hands(static_image_mode=True, max_num_hands=2,
                        min_detection_confidence=0.3) as det:
        for cls in classes:
            imgs = sorted([p for p in cls.rglob("*")
                           if p.suffix.lower() in IMG_EXTS])
            if not imgs:
                print(f"  [SKIP] {cls.name} — no images"); continue

            ok = 0
            for p in imgs:
                img = cv2.imread(str(p))
                if img is None: continue
                res = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not res.multi_hand_landmarks: continue
                feat = frame_feature(res.multi_hand_landmarks)
                if feat.shape != (BOTH_DIM,): continue
                ok += 1
                label = "WORD:" + cls.name.upper()
                for s in augment_frame(feat, 9):
                    s = np.asarray(s).flatten()
                    if len(s) == BOTH_DIM:
                        X_list.append(s); y_list.append(label)

            n_aug = ok * 10
            warn  = f"  !! {len(imgs)-ok} no hand" if ok < len(imgs) else ""
            print(f"  [{'OK' if ok else 'MISS':4s}] {cls.name:30s}"
                  f"  {ok:4d} raw → {n_aug:5d} samples{warn}")

    print(f"[Word Dataset] {len(X_list)} samples  ×  "
          f"{len(set(y_list))} word classes\n")
    return X_list, y_list


# =============================================================================
# BUILD SENTENCE DATASET  (temporal sequences from frame folders)
# =============================================================================

def build_sentence_dataset(sent_dir: str):
    """
    Each sub-folder in sent_dir is a sentence label.
    Inside can be:
      - Direct image files  (flat: sent_dir/label/*.jpg)
      - Numbered sub-folders (nested: sent_dir/label/1/*.jpg, /2/*.jpg ...)
    We treat each numbered sub-folder as one sequence instance.
    """
    classes = sorted([d for d in Path(sent_dir).iterdir()
                      if d.is_dir() and not d.name.startswith(".")])
    if not classes:
        print(f"[Sentence] No classes in '{sent_dir}'")
        return [], []

    print(f"\n[Sentence Dataset] {len(classes)} classes in '{sent_dir}'")
    X_list, y_list = [], []

    with mp_hands.Hands(static_image_mode=True, max_num_hands=2,
                        min_detection_confidence=0.3) as det:
        for cls in classes:
            label = "SENT:" + cls.name.lower().replace(" ", "_")

            # Detect structure: numbered sub-folders vs flat images
            subdirs = sorted([d for d in cls.iterdir()
                              if d.is_dir() and not d.name.startswith(".")])
            direct_imgs = sorted([p for p in cls.iterdir()
                                  if p.suffix.lower() in IMG_EXTS])

            sequences = []  # list of lists-of-image-paths

            if subdirs:
                # Numbered sub-folder structure (Frames_Sentence_Level style)
                for sub in subdirs:
                    imgs = sorted([p for p in sub.rglob("*")
                                   if p.suffix.lower() in IMG_EXTS])
                    if imgs: sequences.append(imgs)
            if direct_imgs:
                # Flat structure — treat all images as one sequence
                sequences.append(direct_imgs)

            if not sequences:
                print(f"  [SKIP] {cls.name} — no images found"); continue

            ok = 0
            for seq_imgs in sequences:
                seq_feats = []
                for p in sorted(seq_imgs):
                    img = cv2.imread(str(p))
                    if img is None: continue
                    res = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    if res.multi_hand_landmarks:
                        seq_feats.append(
                            frame_feature(res.multi_hand_landmarks))

                if len(seq_feats) < 3:
                    continue  # not enough frames for temporal features

                temporal = sequence_to_feature(seq_feats)
                if len(temporal) != SEQ_FEAT_DIM: continue
                ok += 1
                for aug in augment_sequence(temporal, 4):
                    aug = np.asarray(aug).flatten()
                    if len(aug) == SEQ_FEAT_DIM:
                        X_list.append(aug); y_list.append(label)

            n_aug = ok * 5
            print(f"  [{'OK' if ok else 'MISS':4s}] {cls.name:35s}"
                  f"  {ok:4d} seqs → {n_aug:5d} samples")

    print(f"[Sentence Dataset] {len(X_list)} samples  ×  "
          f"{len(set(y_list))} sentence classes\n")
    return X_list, y_list


# =============================================================================
# TRAIN — DUAL MODEL (word model + sentence model, separate)
# =============================================================================

def train_word_model(X, y):
    """Train word/sign classifier on 230-dim frame features."""
    if not X:
        print("[Word Model] No data — skipping."); return None

    Xa = np.vstack(X).astype(np.float64)
    le = LabelEncoder()
    ya = le.fit_transform(y)

    print(f"[Word Model] Training on {len(Xa):,} samples × "
          f"{len(le.classes_)} classes ...")

    mlp = Pipeline([("sc", StandardScaler()),
                    ("mlp", MLPClassifier(
                        hidden_layer_sizes=(512, 256, 256, 128, 64),
                        activation="relu", solver="adam",
                        alpha=0.0005, learning_rate="adaptive",
                        max_iter=1000, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=20,
                        random_state=42))])
    et = ExtraTreesClassifier(n_estimators=400, class_weight="balanced",
                              random_state=42, n_jobs=-1)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=42, n_jobs=-1)

    print("  Fitting Deep MLP    ...", end=" ", flush=True); mlp.fit(Xa, ya); print("done")
    print("  Fitting Extra Trees ...", end=" ", flush=True); et.fit(Xa, ya);  print("done")
    print("  Fitting Rand Forest ...", end=" ", flush=True); rf.fit(Xa, ya);  print("done")

    _print_accuracy_report(Xa, ya, mlp, et, rf, le, "Word")
    return {"mlp": mlp, "et": et, "rf": rf, "le": le, "feat_dim": BOTH_DIM}


def train_sentence_model(X, y):
    """Train sentence classifier on 1380-dim temporal features."""
    if not X:
        print("[Sentence Model] No data — skipping."); return None

    Xa = np.vstack(X).astype(np.float64)
    le = LabelEncoder()
    ya = le.fit_transform(y)

    print(f"[Sentence Model] Training on {len(Xa):,} samples × "
          f"{len(le.classes_)} classes ...")

    mlp = Pipeline([("sc", StandardScaler()),
                    ("mlp", MLPClassifier(
                        hidden_layer_sizes=(512, 256, 128, 64),
                        activation="relu", solver="adam",
                        alpha=0.001, learning_rate="adaptive",
                        max_iter=500, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=15,
                        random_state=42))])
    et = ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                              random_state=42, n_jobs=-1)

    print("  Fitting Deep MLP    ...", end=" ", flush=True); mlp.fit(Xa, ya); print("done")
    print("  Fitting Extra Trees ...", end=" ", flush=True); et.fit(Xa, ya);  print("done")

    _print_accuracy_report(Xa, ya, mlp, et, None, le, "Sentence")
    return {"mlp": mlp, "et": et, "le": le, "feat_dim": SEQ_FEAT_DIM}


def _print_accuracy_report(Xa, ya, mlp, et, rf, le, label):
    if rf is not None:
        p_mlp = mlp.predict_proba(Xa)
        p_et  = et.predict_proba(Xa)
        p_rf  = rf.predict_proba(Xa)
        prob  = 0.45*p_mlp + 0.30*p_et + 0.25*p_rf
    else:
        p_mlp = mlp.predict_proba(Xa)
        p_et  = et.predict_proba(Xa)
        prob  = 0.55*p_mlp + 0.45*p_et
    y_pred = np.argmax(prob, axis=1)

    print(f"\n  [{label}] Per-class accuracy:")
    low = []
    for i, cls in enumerate(le.classes_):
        mask = ya == i
        if not mask.sum(): continue
        acc  = (y_pred[mask] == i).mean() * 100
        bar  = "█" * int(acc/5)
        note = "  ← ADD MORE DATA" if acc < 60 else ""
        disp = cls.replace("WORD:","").replace("SENT:","")
        print(f"    {disp:35s}  {acc:5.1f}%  [{bar:<20s}]{note}")
        if acc < 60: low.append((disp, acc))

    overall = (y_pred == ya).mean() * 100
    print(f"\n  Overall: {overall:.1f}%")
    if low:
        print(f"\n  Low accuracy signs (add more data):")
        for cls, acc in sorted(low, key=lambda x: x[1]):
            print(f"    {cls:35s}  {acc:.0f}%")
    print()


def save_model(word_m, sent_m, path):
    with open(path, "wb") as f:
        pickle.dump({"word": word_m, "sentence": sent_m}, f)
    print(f"[Model] Saved → {path}")

def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# =============================================================================
# LIVE PREDICTION
# =============================================================================

def predict_word(lm_list, word_model):
    if not lm_list or word_model is None: return None, 0.0, None
    feat = frame_feature(lm_list).reshape(1,-1)
    mlp, et, rf, le = (word_model["mlp"], word_model["et"],
                       word_model["rf"],  word_model["le"])
    prob = (0.45*mlp.predict_proba(feat)[0] +
            0.30*et.predict_proba(feat)[0]  +
            0.25*rf.predict_proba(feat)[0])
    temp  = 0.7
    prob  = np.power(prob, 1.0/temp); prob /= prob.sum()+1e-9
    idx   = int(np.argmax(prob))
    raw   = le.inverse_transform([idx])[0]
    disp  = raw.replace("WORD:","").replace("_"," ").title()
    return disp, float(prob[idx]), raw


def predict_sentence(seq_feats, sent_model):
    if len(seq_feats) < 3 or sent_model is None: return None, 0.0
    temporal = sequence_to_feature(seq_feats).reshape(1,-1)
    mlp, et, le = sent_model["mlp"], sent_model["et"], sent_model["le"]
    prob  = 0.55*mlp.predict_proba(temporal)[0] + \
            0.45*et.predict_proba(temporal)[0]
    idx   = int(np.argmax(prob))
    raw   = le.inverse_transform([idx])[0]
    disp  = raw.replace("SENT:","").replace("_"," ").title()
    return disp, float(prob[idx])


# =============================================================================
# SMOOTHERS
# =============================================================================

class WordSmoother:
    def __init__(self, window=8):
        self.w = window; self.hist = []
    def update(self, label, conf):
        self.hist.append((label, conf))
        if len(self.hist) > self.w: self.hist.pop(0)
    def get(self):
        labels = [h[0] for h in self.hist if h[0]]
        if not labels: return None, 0.0
        top  = Counter(labels).most_common(1)[0][0]
        conf = float(np.mean([h[1] for h in self.hist if h[0]==top]))
        return top, conf


class SentenceBuffer:
    """
    Accumulates frame features over a time window, then predicts
    the sentence being signed.
    Window = 3 seconds at ~20fps = 60 frames.
    """
    def __init__(self, window_sec=3.0, fps=20):
        self.max_len = int(window_sec * fps)
        self.buffer  = deque(maxlen=self.max_len)
        self.last_pred_time = 0.0
        self.pred_interval  = 1.5   # predict every 1.5 seconds

    def add_frame(self, feat: np.ndarray):
        self.buffer.append(feat)

    def should_predict(self, now):
        return (now - self.last_pred_time) >= self.pred_interval \
               and len(self.buffer) >= 10

    def get_sequence(self):
        return list(self.buffer)

    def clear(self):
        self.buffer.clear()


# =============================================================================
# AUDIO / LOGGING
# =============================================================================

def speak(text: str):
    def _r():
        c = text.replace("_"," ")
        os.system(f'say "{c}" 2>/dev/null')
        os.system(f'espeak "{c}" 2>/dev/null')
    threading.Thread(target=_r, daemon=True).start()

def log_det(label, conf, mode):
    new = not os.path.exists("detections.csv")
    with open("detections.csv","a",newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["timestamp","mode","label","confidence"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    mode, label, f"{conf:.3f}"])


# =============================================================================
# DRAWING
# =============================================================================

def lcolor(label: str):
    h = int(hashlib.md5(label.encode()).hexdigest(), 16)
    return (max((h>>16)&0xFF,80), max((h>>8)&0xFF,80), max(h&0xFF,80))

def draw_banner(frame, disp, conf, mode):
    h, w = frame.shape[:2]
    color = lcolor(disp)
    ov = frame.copy()
    cv2.rectangle(ov,(0,h-145),(w,h),color,-1)
    cv2.addWeighted(ov,0.78,frame,0.22,0,frame)
    mode_tag = "[SENTENCE]" if mode=="sentence" else "[WORD]"
    cv2.putText(frame, mode_tag, (30,h-110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,200), 2)
    cv2.putText(frame, disp, (30,h-60),
                cv2.FONT_HERSHEY_DUPLEX, 2.2, (255,255,255), 4)
    cv2.putText(frame, f"{conf*100:.0f}% confident",
                (32,h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230,230,230), 2)

def draw_conf_bar(frame, disp, conf, thresh):
    x0,y0,bw,bh = 10,45,340,22
    cv2.rectangle(frame,(x0,y0),(x0+bw,y0+bh),(40,40,40),-1)
    fill  = int(conf*bw)
    color = lcolor(disp) if (disp and conf>=thresh) else (80,80,180)
    if fill: cv2.rectangle(frame,(x0,y0),(x0+fill,y0+bh),color,-1)
    tx = x0 + int(thresh*bw)
    cv2.line(frame,(tx,y0-5),(tx,y0+bh+5),(255,255,255),2)
    lbl = disp if disp else "---"
    cv2.putText(frame, f"{lbl}  {conf*100:.0f}%  (thresh {thresh*100:.0f}%)",
                (x0,y0+bh+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210,210,210), 1)

def draw_legend(frame, word_classes, sent_classes, active_raw):
    h, w  = frame.shape[:2]
    col_w = 160; item_h = 18; max_r = (h-40)//(item_h+2)
    all_cls = [(c, "W") for c in word_classes] + \
              [(c, "S") for c in sent_classes]
    for ci, col_start in enumerate([0, max_r]):
        col = all_cls[col_start:col_start+max_r]
        x   = w - col_w*(2-ci) - 5; y = 10
        for cls, ctype in col:
            raw  = ("WORD:" if ctype=="W" else "SENT:") + cls
            disp = cls.replace("WORD:","").replace("SENT:","")
            disp = disp.replace("_"," ").title()[:18]
            act  = raw == active_raw
            bg   = lcolor(raw) if act else (20,20,40) if ctype=="S" else (25,25,25)
            cv2.rectangle(frame,(x,y),(x+col_w-4,y+item_h),bg,-1)
            prefix = "S:" if ctype=="S" else "W:"
            cv2.putText(frame, prefix+disp, (x+3,y+13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)
            y += item_h+2

def draw_hud(frame, fps, disp, conf, thresh, n_hands,
             word_classes, sent_classes, active_raw, banner,
             mode, sent_buf_len):
    h, w = frame.shape[:2]
    mode_col = (0,200,255) if mode=="sentence" else (0,255,0)
    cv2.putText(frame,
                f"FPS:{fps:.0f}  Hands:{n_hands}  "
                f"Mode:{'SENTENCE' if mode=='sentence' else 'WORD'}  "
                f"BufFrames:{sent_buf_len}",
                (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_col, 2)
    draw_conf_bar(frame, disp, conf, thresh)
    draw_legend(frame, word_classes, sent_classes, active_raw)
    cv2.putText(frame,
                "[M]Mode [S]Snap [+/-]Thresh [C]Collect [Q]Quit | terminal:exit",
                (10,h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150,150,150), 1)
    if banner and disp:
        draw_banner(frame, disp, conf, mode)

    # Sentence buffer progress bar
    if mode=="sentence" and sent_buf_len > 0:
        bw  = 200; bh = 8
        x0  = 10; y0 = 75
        cv2.rectangle(frame,(x0,y0),(x0+bw,y0+bh),(40,40,40),-1)
        fill = min(int(sent_buf_len / 60 * bw), bw)
        cv2.rectangle(frame,(x0,y0),(x0+fill,y0+bh),(0,200,255),-1)
        cv2.putText(frame,"Sentence buffer",
                    (x0,y0+20), cv2.FONT_HERSHEY_SIMPLEX, 0.4,(150,200,255),1)


# =============================================================================
# DATA COLLECTION (word photos)
# =============================================================================

def collect_mode(dataset_dir, cap, hands):
    classes = sorted([d.name for d in Path(dataset_dir).iterdir()
                      if d.is_dir() and not d.name.startswith(".")])
    if not classes:
        print("[Collect] No word folders found."); return "quit"

    idx = 0; captured = 0
    print(f"\n[Collect] {len(classes)} signs. SPACE=capture N=next P=prev D=done Q=quit\n")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame,1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = hands.process(rgb)
        rgb.flags.writeable = True
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame,lm,mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style())

        cls_name = classes[idx]
        cls_path = Path(dataset_dir)/cls_name
        existing = len([p for p in cls_path.iterdir()
                        if p.suffix.lower() in IMG_EXTS]) if cls_path.exists() else 0
        h,w = frame.shape[:2]
        ov  = frame.copy()
        cv2.rectangle(ov,(0,0),(w,82),(20,20,80),-1)
        cv2.addWeighted(ov,0.7,frame,0.3,0,frame)
        cv2.putText(frame,f"Collecting: {cls_name.upper()}",
                    (10,36),cv2.FONT_HERSHEY_DUPLEX,1.0,(255,255,100),2)
        cv2.putText(frame,f"In folder: {existing}  |  Session: {captured}",
                    (10,63),cv2.FONT_HERSHEY_SIMPLEX,0.55,(200,200,200),1)
        cv2.putText(frame,"SPACE=capture  N=next  P=prev  D=done",
                    (10,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.42,(150,150,150),1)
        hand_ok = res.multi_hand_landmarks is not None
        dot_c   = (0,255,0) if hand_ok else (0,0,255)
        cv2.circle(frame,(w-30,30),14,dot_c,-1)
        cv2.imshow("ISL Sign Classifier",frame)
        key = cv2.waitKey(1) & 0xFF

        if key==ord(' '):
            if hand_ok:
                cls_path.mkdir(parents=True,exist_ok=True)
                ts   = time.strftime("%Y%m%d_%H%M%S_%f")
                p    = cls_path/f"{cls_name}_{ts}.jpg"
                cv2.imwrite(str(p),frame)
                captured += 1; print(f"  [Captured] {cls_name} #{existing+1}")
            else: print("  [Skip] No hand")
        elif key in (ord('n'),ord('N')): idx=(idx+1)%len(classes)
        elif key in (ord('p'),ord('P')): idx=(idx-1)%len(classes)
        elif key in (ord('d'),ord('D')): return "retrain"
        elif key in (ord('q'),ord('Q')) or _exit_flag.is_set(): return "quit"
    return "quit"


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="ISL Classifier v6 — Word + Sentence")
    parser.add_argument("--word-dataset",     default="dataset",
                        help="Folder with word/sign image classes")
    parser.add_argument("--sentence-dataset", default="sentence_dataset",
                        help="Folder with sentence frame classes")
    parser.add_argument("--model",            default="isl_model.pkl")
    parser.add_argument("--retrain",          action="store_true")
    parser.add_argument("--collect",          action="store_true")
    parser.add_argument("--threshold",        type=float, default=0.45)
    parser.add_argument("--extract-videos",   default=None,
                        help="Path to Videos_Sentence_Level folder to extract frames from")
    parser.add_argument("--max-frames",       type=int, default=60,
                        help="Max frames to extract per video (default 60)")
    args = parser.parse_args()

    # ── Step 0: Extract video frames if requested ─────────────────────────
    if args.extract_videos:
        print(f"\n[Extract] Extracting frames from: {args.extract_videos}")
        print(f"[Extract] Saving frames to:        {args.sentence_dataset}\n")
        extract_all_videos(args.extract_videos, args.sentence_dataset,
                           args.max_frames)
        print("[Extract] Done! Now run without --extract-videos to train.\n")
        if not os.path.isdir(args.word_dataset):
            return   # just extracted, don't train yet

    # ── Step 1: Train or load model ───────────────────────────────────────
    def retrain():
        print("\n" + "="*60)
        print("TRAINING WORD MODEL")
        print("="*60)
        Xw, yw = [], []
        if os.path.isdir(args.word_dataset):
            Xw, yw = build_word_dataset(args.word_dataset)

        print("="*60)
        print("TRAINING SENTENCE MODEL")
        print("="*60)
        Xs, ys = [], []
        if os.path.isdir(args.sentence_dataset):
            Xs, ys = build_sentence_dataset(args.sentence_dataset)

        word_m = train_word_model(Xw, yw)
        sent_m = train_sentence_model(Xs, ys)
        save_model(word_m, sent_m, args.model)
        save_fp(args.word_dataset, args.sentence_dataset, args.model)
        return word_m, sent_m

    if args.retrain or needs_retrain(args.word_dataset,
                                      args.sentence_dataset, args.model):
        word_model, sent_model = retrain()
    else:
        print(f"[Model] Loading '{args.model}' ...")
        m = load_model(args.model)
        word_model = m.get("word")
        sent_model = m.get("sentence")
        if word_model:
            print(f"  Word classes:     {list(word_model['le'].classes_)[:5]}...")
        if sent_model:
            print(f"  Sentence classes: {list(sent_model['le'].classes_)[:5]}...")
        print()

    word_classes = ([c.replace("WORD:","") for c in word_model["le"].classes_]
                    if word_model else [])
    sent_classes = ([c.replace("SENT:","") for c in sent_model["le"].classes_]
                    if sent_model else [])

    threshold  = args.threshold
    w_smoother = WordSmoother(window=8)
    sent_buf   = SentenceBuffer(window_sec=3.0, fps=20)

    # Start in sentence mode if sentence model exists, else word mode
    mode = "sentence" if sent_model else "word"

    print(f"[Config] Threshold={threshold:.2f}  Mode={mode.upper()}")
    print(f"[Config] Word signs: {len(word_classes)}  |  Sentences: {len(sent_classes)}\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Cannot open webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time      = time.time()
    banner_until   = 0.0
    last_spoken    = {}
    SPEAK_CD       = 3.5
    CONFIRM_HOLD   = 0.65
    above_since    = {}
    active_display = None
    active_raw     = None
    active_conf    = 0.0
    active_mode    = "word"
    recording      = False
    vwriter        = None
    rec_left       = 0

    with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                        min_detection_confidence=0.60,
                        min_tracking_confidence=0.55) as hands:

        if args.collect and os.path.isdir(args.word_dataset):
            r = collect_mode(args.word_dataset, cap, hands)
            if r == "retrain":
                word_model, sent_model = retrain()
                word_classes = [c.replace("WORD:","")
                                for c in word_model["le"].classes_]
                w_smoother = WordSmoother(window=8)
            elif r == "quit":
                cap.release(); cv2.destroyAllWindows(); return

        print("Live detection started.\n")
        print("  M key = toggle Word ↔ Sentence mode")
        print("  In SENTENCE mode: hold the sign for ~3 seconds\n")

        while True:
            ret, frame = cap.read()
            if not ret: break

            frame = cv2.flip(frame,1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            now = time.time()

            lm_list = []; n_hands = 0
            if results.multi_hand_landmarks:
                n_hands = len(results.multi_hand_landmarks)
                lm_list = results.multi_hand_landmarks
                for lm in lm_list:
                    mp_drawing.draw_landmarks(frame,lm,mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style())

            # ── WORD MODE ─────────────────────────────────────────────────
            if mode == "word":
                disp, conf, raw = predict_word(lm_list, word_model)
                w_smoother.update(raw, conf)
                s_raw, s_conf = w_smoother.get()
                s_disp = s_raw.replace("WORD:","").replace("_"," ").title() \
                         if s_raw else None

                if s_raw and s_conf >= threshold:
                    if s_raw not in above_since: above_since = {s_raw: now}
                    if now - above_since.get(s_raw, now) >= CONFIRM_HOLD:
                        active_display = s_disp; active_raw = s_raw
                        active_conf = s_conf;    banner_until = now + 2.5
                        active_mode = "word"
                        if now - last_spoken.get(s_raw,0) > SPEAK_CD:
                            print(f"[WORD] {s_disp}  ({s_conf*100:.0f}%)")
                            speak(s_disp); log_det(s_raw, s_conf, "word")
                            last_spoken[s_raw] = now
                else:
                    above_since = {}
                show_d = active_display if now<banner_until else s_disp
                show_c = active_conf    if now<banner_until else (s_conf or 0.0)
                show_r = active_raw     if now<banner_until else s_raw

            # ── SENTENCE MODE ─────────────────────────────────────────────
            else:
                if lm_list:
                    feat = frame_feature(lm_list)
                    sent_buf.add_frame(feat)

                show_d = active_display if now < banner_until else None
                show_c = active_conf    if now < banner_until else 0.0
                show_r = active_raw     if now < banner_until else None

                if sent_buf.should_predict(now) and sent_model:
                    seq   = sent_buf.get_sequence()
                    s_disp, s_conf = predict_sentence(seq, sent_model)
                    sent_buf.last_pred_time = now

                    if s_disp and s_conf >= threshold:
                        active_display = s_disp
                        active_raw     = "SENT:" + s_disp.lower().replace(" ","_")
                        active_conf    = s_conf
                        banner_until   = now + 3.0
                        active_mode    = "sentence"
                        sent_key = "SENT:" + s_disp
                        if now - last_spoken.get(sent_key, 0) > SPEAK_CD:
                            print(f"[SENTENCE] {s_disp}  ({s_conf*100:.0f}%)")
                            speak(s_disp)
                            log_det(active_raw, s_conf, "sentence")
                            last_spoken[sent_key] = now

            banner = now < banner_until
            fps    = 1.0 / max(now-prev_time, 1e-6); prev_time = now

            draw_hud(frame, fps, show_d, show_c, threshold, n_hands,
                     word_classes, sent_classes, show_r, banner,
                     mode, len(sent_buf.buffer))

            if recording:
                cv2.circle(frame,(frame.shape[1]-30,30),12,(0,0,255),-1)
                cv2.putText(frame,"REC",(frame.shape[1]-80,38),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
                vwriter.write(frame); rec_left -= 1
                if rec_left <= 0:
                    recording=False; vwriter.release(); vwriter=None
                    print("[Record] Saved.")

            cv2.imshow("ISL Sign Classifier", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'),ord('Q')) or _exit_flag.is_set(): break
            elif key in (ord('m'),ord('M')):
                mode = "sentence" if mode=="word" else "word"
                sent_buf.clear()
                print(f"[Mode] → {mode.upper()}")
            elif key in (ord('c'),ord('C')):
                if os.path.isdir(args.word_dataset):
                    r = collect_mode(args.word_dataset, cap, hands)
                    if r=="retrain":
                        word_model, sent_model = retrain()
                        word_classes = [c.replace("WORD:","")
                                        for c in word_model["le"].classes_]
                        w_smoother = WordSmoother(window=8)
                    elif r=="quit": break
            elif key in (ord('s'),ord('S')):
                os.makedirs("snapshots",exist_ok=True)
                p=f"snapshots/{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(p,frame); print(f"[Snapshot] {p}")
            elif key in (ord('r'),ord('R')) and not recording:
                os.makedirs("recordings",exist_ok=True)
                p=f"recordings/{time.strftime('%Y%m%d_%H%M%S')}.avi"
                h2,w2=frame.shape[:2]
                vwriter=cv2.VideoWriter(p,cv2.VideoWriter_fourcc(*"XVID"),20,(w2,h2))
                rec_left=5*20; recording=True; print(f"[Record] → {p}")
            elif key in (ord('+'),ord('=')):
                threshold=min(threshold+0.02,0.99); print(f"[Thresh] {threshold:.2f}")
            elif key==ord('-'):
                threshold=max(threshold-0.02,0.15); print(f"[Thresh] {threshold:.2f}")

    cap.release()
    if vwriter: vwriter.release()
    cv2.destroyAllWindows()
    print("\n[Done] Log saved to detections.csv")


if __name__ == "__main__":
    main()