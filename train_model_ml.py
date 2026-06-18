import os
import cv2
import numpy as np
import joblib

from skimage.feature import hog
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# =========================
# SETTINGS (MUST MATCH APP)
# =========================
IMAGE_SIZE = 224
MAX_IMAGES = 1865

LABELS = {
    "alert": 0,
    "angry": 1,
    "sad": 2,
    "happy": 3,
    "relax": 4
}

FOLDERS = ["alert", "angry", "sad", "happy", "relax"]

# =========================
# FEATURE FUNCTION
# =========================
def extract_features(img):

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.equalizeHist(img)

    features = hog(
        img,
        orientations=12,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True
    )

    mean = np.mean(img)
    std = np.std(img)

    features = np.concatenate([features, [mean, std]])

    return features


# =========================
# LOAD DATA
# =========================
X = []
y = []

for folder in FOLDERS:

    if not os.path.exists(folder):
        print("Missing:", folder)
        continue

    count = 0

    for img_name in os.listdir(folder):

        if count >= MAX_IMAGES:
            break

        path = os.path.join(folder, img_name)
        img = cv2.imread(path)

        if img is None:
            continue

        try:
            features = extract_features(img)
            X.append(features)
            y.append(LABELS[folder])
            count += 1

        except:
            continue

    print(folder, "loaded:", count)


X = np.array(X)
y = np.array(y)

print("Feature shape:", X.shape)

# =========================
# SHUFFLE
# =========================
X, y = shuffle(X, y, random_state=42)

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# =========================
# SCALE
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# MODEL
# =========================
model = SVC(
    kernel="rbf",
    C=20,
    gamma="scale",
    class_weight="balanced"
)

print("Training model...")
model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# =========================
# SAVE
# =========================
joblib.dump(model, "dog_emotion_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Saved successfully!")