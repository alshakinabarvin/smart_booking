"""
model/train.py
Script to train a CNN binary classifier (MobileNetV2 Transfer Learning)
to detect whether a parking spot is "occupied" or "empty".

Assumes dataset is stored in:
smart booking/parking_dataset/
  ├── empty/
  └── occupied/
"""

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "parking_dataset")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "model", "parking_cnn.h5")

IMG_SIZE = (64, 64) # Match what cnn_model.py expects for inference
BATCH_SIZE = 32
EPOCHS = 10

def build_model():
    """Builds a lightweight MobileNetV2 based model for fast binary classification."""
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train():
    if not os.path.exists(DATASET_DIR):
        print(f"❌ Error: Dataset directory '{DATASET_DIR}' not found.")
        print("Please create it and add 'empty' and 'occupied' subfolders with images.")
        return

    print(f"✅ Found dataset directory: {DATASET_DIR}")
    print("Preparing data generators...")

    # Data Augmentation for training
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2 # 20% validation split
    )

    print("Loading Training Data...")
    train_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='training'
    )

    print("Loading Validation Data...")
    val_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='validation'
    )

    # Note: flow_from_directory infers class indices alphabetically.
    # empty = 0, occupied = 1.
    # This precisely matches cnn_model.py where (p > 0.5) => True (Occupied)
    print("Class Indices:", train_generator.class_indices)

    model = build_model()
    model.summary()

    print(f"\n🚀 Starting training for {EPOCHS} epochs...")
    
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator
    )

    print(f"\n💾 Saving model to {MODEL_SAVE_PATH}...")
    model.save(MODEL_SAVE_PATH)
    print("✅ Model saved successfully. It will now be loaded automatically by app.py.")

if __name__ == "__main__":
    train()
