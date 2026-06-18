import os
import cv2
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

image_size = 128

X = []
y = []

labels = {
    "alert": 0,
    "angry": 1,
    "frown": 2,
    "happy": 3,
    "relax": 4
}

folders = [
    "alert",
    "angry",
    "frown",
    "happy",
    "relax"
]

for folder in folders:

    for image_name in os.listdir(folder)[:500]:

        image_path = os.path.join(
            folder,
            image_name
        )

        image = cv2.imread(image_path)

        if image is not None:

            image = cv2.resize(
                image,
                (image_size, image_size)
            )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            image = image.flatten()

            X.append(image)

            y.append(labels[folder])

X = np.array(X)
y = np.array(y)

X = X / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = SVC(
    kernel='rbf',
    C=10,
    gamma='scale'
)

print("Training model...")

model.fit(X_train, y_train)

joblib.dump(
    model,
    "dog_emotion_model.pkl"
)

print("Model saved successfully!")