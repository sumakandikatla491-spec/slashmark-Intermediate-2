# 1. Imports
import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 2. Load Dataset Labels
df = pd.read_csv("train.csv")  # APTOS 2019 CSV
df['diagnosis'].value_counts().plot(kind='bar', title='Class Distribution')
plt.show()

# 3. Preprocess Images
IMG_SIZE = 128  # You can increase to 224 if you have a powerful GPU
def load_images(dataframe, img_dir, img_size=IMG_SIZE):
    images = []
    labels = []
    for i in range(len(dataframe)):
        img_name = dataframe['id_code'][i]
        label = dataframe['diagnosis'][i]
        path = os.path.join(img_dir, img_name + '.png')
        image = cv2.imread(path)
        image = cv2.resize(image, (img_size, img_size))
        image = image / 255.0  # Normalize
        images.append(image)
        labels.append(label)
    return np.array(images), to_categorical(np.array(labels), num_classes=5)

# 4. Prepare Data
X, y = load_images(df, 'train_images/')  # Folder with image files
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 5. Data Augmentation
train_datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)
train_generator = train_datagen.flow(X_train, y_train, batch_size=32)

# 6. Build CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),
    BatchNormalization(),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    BatchNormalization(),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    BatchNormalization(),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(5, activation='softmax')  # 5 classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# 7. Train the Model
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ReduceLROnPlateau(patience=2)
]

history = model.fit(
    train_generator,
    validation_data=(X_val, y_val),
    epochs=25,
    callbacks=callbacks
)

# 8. Evaluate the Model
loss, acc = model.evaluate(X_val, y_val)
print(f"Validation Accuracy: {acc:.2f}")

# 9. Plot Accuracy and Loss
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title('Accuracy')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title('Loss')
plt.show()
