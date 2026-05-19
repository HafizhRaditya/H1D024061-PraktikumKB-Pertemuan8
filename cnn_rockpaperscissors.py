import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

print("--- Menyiapkan Data Gambar ---")

# 1. Menentukan path dataset
dataset_path = "./rockpaperscissors/train"

# Pengecekan path agar tidak error
if not os.path.exists(dataset_path):
    print("ERROR: Folder 'rockpaperscissors' tidak ditemukan! Pastikan sudah diekstrak di folder yang sama.")
    exit()

# 2. Menerapkan ImageDataGenerator untuk augmentasi dan split data (80% Train, 20% Validasi)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 3. Membangun arsitektur CNN
print("\n--- Membangun Model CNN ---")
model = Sequential([
    # Layer Konvolusi 1
    Conv2D(32, (3,3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2,2),
    # Layer Konvolusi 2
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    # Layer Konvolusi 3
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    # Flatten & Fully Connected Layer
    Flatten(),
    Dense(512, activation='relu'),
    Dense(3, activation='softmax') # 3 Neuron karena ada 3 kelas (Batu, Gunting, Kertas)
])

# Menampilkan summary model
model.summary()

# 4. Kompilasi Model
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# 5. Model Fitting (Proses Pelatihan)
print("\n--- Memulai Pelatihan Model (Harap Sabar, memproses gambar memakan waktu) ---")
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)

# 6. Evaluasi Performa Model
print("\n--- Evaluasi Model pada Data Validasi ---")
val_loss, val_acc = model.evaluate(validation_generator)
print(f'Validation loss: {val_loss:.4f}, Validation accuracy: {val_acc:.4f}')

# 7. Memprediksi Hasil pada Data Validasi
print("\n--- Contoh Hasil Prediksi Probabilitas Output ---")
predictions = model.predict(validation_generator)
print(predictions[:5]) # Menampilkan 5 prediksi pertama saja agar terminal tidak kepenuhan