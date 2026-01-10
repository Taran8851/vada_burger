import tensorflow as tf
import numpy as np
from tensorflow.keras import models,layers,utils

DATA_DIR = "C:\Users\Taran\vscode\Vada_pav"

train_ds = utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,      # 20% for validation
    subset="training",
    seed=123,                  # IMPORTANT: reproducibility
    image_size=(64, 64),
    batch_size=32
)

val_ds = utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(64, 64),
    batch_size=32
)
train_ds = train_ds.map(
    lambda x, y: (tf.image.rgb_to_grayscale(x) / 255.0, y)
)
val_ds = val_ds.map(
    lambda x, y: (tf.image.rgb_to_grayscale(x) / 255.0, y)
)

# Removed the redundant scaling operations below
# train_ds = train_ds.map(lambda x, y: (x/255.0, y))
# val_ds   = val_ds.map(lambda x, y: (x/255.0, y))

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(64,64,1)), # Changed input_shape to (64,64,1)
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid")  # binary classification
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)



model.fit(
    train_ds,
    epochs=12
)
model.evaluate(val_ds)