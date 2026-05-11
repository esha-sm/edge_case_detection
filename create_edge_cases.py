import cv2
import os
import random

input_folder = "dataset/normal"
output_folder = "dataset/edge_case"

os.makedirs(output_folder, exist_ok=True)

for img_name in os.listdir(input_folder):
    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    choice = random.choice(["blur", "dark", "noise"])

    if choice == "blur":
        img = cv2.GaussianBlur(img, (15, 15), 0)

    elif choice == "dark":
        img = (img * 0.4).astype("uint8")

    elif choice == "noise":
        noise = (random.random() * 50)
        img = img + noise
        img = img.astype("uint8")

    cv2.imwrite(os.path.join(output_folder, img_name), img)

print("Edge case images created!")