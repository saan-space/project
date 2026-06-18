import os

folders = ["alert", "angry", "sad", "happy", "relax"]

for folder in folders:

    folder_path = folder

    if os.path.isdir(folder_path):

        image_count = len(os.listdir(folder_path))

        print(folder, ":", image_count, "images")