"""
**EdgeDrive AI: Edge Case Detection in Autonomous Driving**

This project builds a Convolutional Neural Network (CNN) to 
classify driving scenes into:
1. Normal conditions
2. Edge-case conditions (blur, noise, low visibility)

The goal is to simulate challenges faced by self-driving cars.
"""

# Import required libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.preprocessing import image
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd


# SET PARAMETERS

IMG_SIZE = (128, 128)   # Resize all images to 128x128
BATCH_SIZE = 32         # Number of images processed at once


# DATA LOADING + PREPROCESSING
"""
We use ImageDataGenerator to:
- Normalize pixel values (rescale)
- Split data into training (80%) and validation (20%)
- Apply augmentation to improve generalization
"""

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,     # Random rotation
    zoom_range=0.1,        # Zoom in/out
    horizontal_flip=True   # Flip images
)

# Load training data
train_data = datagen.flow_from_directory(
    "dataset",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)
# Load validation data
val_data = datagen.flow_from_directory(
    "dataset",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False   # IMPORTANT for confusion matrix
)

# BUILD CNN MODEL
"""
We construct a Convolutional Neural Network:
- Conv layers extract visual features
- Pooling reduces dimensionality
- Dense layers perform classification
"""

model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(128,128,3)),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dropout(0.5),   # Prevent overfitting

    tf.keras.layers.Dense(1, activation="sigmoid")  # Binary output
])


# COMPILE MODEL
"""
- Adam optimizer adjusts learning
- Binary crossentropy used for classification
- Accuracy tracks performance
"""

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# TRAIN MODEL
"""
The model learns patterns over multiple epochs.
Validation data checks generalization performance.
"""

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# SAVE MODEL
model.save("my_model.keras")

print("Training complete!")


# CREATE DATAFRAME FOR VISUALIZATION
df = pd.DataFrame({
    'Epoch': range(1, len(history.history['accuracy']) + 1),
    'Train Accuracy': history.history['accuracy'],
    'Validation Accuracy': history.history['val_accuracy'],
    'Train Loss': history.history['loss'],
    'Validation Loss': history.history['val_loss']
})


# ACCURACY GRAPH
plt.figure(figsize=(8,5))
sns.lineplot(data=df, x='Epoch', y='Train Accuracy', label='Train Accuracy')
sns.lineplot(data=df, x='Epoch', y='Validation Accuracy', label='Validation Accuracy')

plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()


# LOSS GRAPH
plt.figure(figsize=(8,5))
sns.lineplot(data=df, x='Epoch', y='Train Loss', label='Train Loss')
sns.lineplot(data=df, x='Epoch', y='Validation Loss', label='Validation Loss')

plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()


# TEST MODEL ON SINGLE IMAGE
model = tf.keras.models.load_model("my_model.keras")

img_path = "dataset/edge_case/0a0c3694-24b5193a.jpg"  

img = image.load_img(img_path, target_size=IMG_SIZE)
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

print("Prediction:", prediction[0][0])


# CONFUSION MATRIX
"""
Compares actual vs predicted values
to evaluate model performance
"""

val_data.reset()

val_preds = model.predict(val_data)
y_pred = (val_preds > 0.5).astype(int).flatten()
y_true = val_data.classes

cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)


# CONFUSION MATRIX PLOT
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Edge Case', 'Normal'],
            yticklabels=['Edge Case', 'Normal'])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


# CLASS DISTRIBUTION
labels = ['Edge Case', 'Normal']
counts = [sum(y_true==0), sum(y_true==1)]

sns.barplot(x=labels, y=counts)
plt.title('Class Distribution')
plt.ylabel('Number of Images')
plt.show()