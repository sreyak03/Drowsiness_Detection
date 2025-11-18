import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ==================================
# PATHS
# ==================================
BASE_DIR = "./dataset_new"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

print("Train:", TRAIN_DIR)
print("Test:", TEST_DIR)

# ==================================
# PARAMETERS
# ==================================
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20  # automatic early stopping will prevent overfitting

# ==================================
# DATA GENERATORS
# ==================================
train_gen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
)

train_batches = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="training",
    class_mode="binary"
)

val_batches = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation",
    class_mode="binary"
)

test_batches = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False,
    class_mode="binary"
)

# ==================================
# MODEL (EfficientNetB0)
# ==================================
base = EfficientNetB0(include_top=False, weights="imagenet",
                      input_shape=(IMG_SIZE, IMG_SIZE, 3))

# fine-tune last 25 layers
for layer in base.layers[:-25]:
    layer.trainable = False

x = GlobalAveragePooling2D()(base.output)
x = BatchNormalization()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
output = Dense(1, activation="sigmoid")(x)  # binary output

model = Model(base.input, output)

model.compile(
    optimizer=Adam(1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==================================
# CALLBACKS
# ==================================
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
    ReduceLROnPlateau(patience=3, factor=0.3),
    ModelCheckpoint("drowsy_model.h5", save_best_only=True)
]

# ==================================
# TRAIN
# ==================================
history = model.fit(
    train_batches,
    validation_data=val_batches,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==================================
# SAVE MODEL
# ==================================
model.save("drowsy_model.h5")
print("\n Model Saved ✔")

# ==================================
# TEST ACCURACY
# ==================================
loss, acc = model.evaluate(test_batches)
print(f"\nTest Accuracy: {acc*100:.2f}%")