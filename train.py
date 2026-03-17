import numpy as np
import pickle
import cv2
import tensorflow as tf
from os import listdir
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.preprocessing.image import img_to_array

EPOCHS = 10
BS = 32
default_image_size = (256, 256)

directory_root = "dataset"   # IMPORTANT

image_list = []
label_list = []

print("[INFO] Loading images...")

for plant_folder in listdir(directory_root):
    for disease_folder in listdir(f"{directory_root}/{plant_folder}"):
        for image in listdir(f"{directory_root}/{plant_folder}/{disease_folder}")[:200]:
            image_path = f"{directory_root}/{plant_folder}/{disease_folder}/{image}"
            if image_path.endswith(".jpg"):
                image = cv2.imread(image_path)
                image = cv2.resize(image, default_image_size)
                image_list.append(img_to_array(image))
                label_list.append(disease_folder)

image_list = np.array(image_list, dtype=np.float32) / 255.0

lb = LabelBinarizer()
labels = lb.fit_transform(label_list)

pickle.dump(lb, open("label_transform.pkl", "wb"))

x_train, x_test, y_train, y_test = train_test_split(
    image_list, labels, test_size=0.2, random_state=42
)

model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(256,256,3)),
    MaxPooling2D(),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(len(lb.classes_), activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

print("[INFO] Training model...")
model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=EPOCHS)

model.save("final_model.h5")
print("Model saved!")