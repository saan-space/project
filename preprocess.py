import os
import cv2
import numpy as np

image_size = 128

X = []
y = []

labels = {
    "alert": 0,
    "angry": 1,
    "sad": 2,
    "happy": 3,
    "relax": 4
}

folders = ["alert", "angry", "sad", "happy", "relax"]

for folder in folders:

    for image_name in os.listdir(folder):

        image_path = os.path.join(folder, image_name)

        image = cv2.imread(image_path)

        if image is not None:

            image = cv2.resize(
                image,
                (image_size, image_size)
            )

            X.append(image)

            y.append(labels[folder])

X = np.array(X)

y = np.array(y)


print("Images loaded:", len(X))
print("Image shape:", X.shape)
print("Labels shape:", y.shape)