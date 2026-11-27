"""
Vada Pav vs Burger image classifier (binary CNN).

Usage:
    python vdpaw.py                      # train, evaluate, save model + plot
    python vdpaw.py --predict img.jpg    # classify a single image with the saved model
"""
import argparse
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, utils

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Vada_pav")          # contains burger/ and "vada pav"/
MODEL_PATH = os.path.join(BASE_DIR, "burger_vadapav_model.keras")
PLOT_PATH = os.path.join(BASE_DIR, "training_history.png")

IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 30
SEED = 123


def load_datasets():
    common = dict(
        validation_split=0.2,   # 20% for validation
        seed=SEED,              # same seed -> no overlap between train/val
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
    )
    train_ds = utils.image_dataset_from_directory(DATA_DIR, subset="training", **common)
    val_ds = utils.image_dataset_from_directory(DATA_DIR, subset="validation", **common)
    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    return train_ds, val_ds, class_names


def build_model():
    augment = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="augmentation")

    model = models.Sequential([
        layers.Input(shape=IMG_SIZE + (3,)),
        layers.Rescaling(1.0 / 255),   # normalisation is inside the model
        augment,                       # only active during training

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),   # binary classification
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def plot_history(history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = history.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(h["accuracy"], label="train")
    ax1.plot(h["val_accuracy"], label="validation")
    ax1.set_title("Accuracy"); ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(h["loss"], label="train")
    ax2.plot(h["val_loss"], label="validation")
    ax2.set_title("Loss"); ax2.set_xlabel("epoch"); ax2.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=120)
    print(f"Saved training curves to {PLOT_PATH}")


def evaluate(model, val_ds, class_names):
    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"\nValidation loss: {loss:.4f}  accuracy: {acc:.4f}")

    y_true, y_pred = [], []
    for x, y in val_ds:
        p = model.predict(x, verbose=0).ravel()
        y_pred.extend((p > 0.5).astype(int))
        y_true.extend(y.numpy().ravel().astype(int))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(f"{'':>12}" + "".join(f"{c:>12}" for c in class_names))
    for i, c in enumerate(class_names):
        print(f"{c:>12}" + "".join(f"{v:>12}" for v in cm[i]))
    for i, c in enumerate(class_names):
        tp = cm[i, i]
        precision = tp / max(cm[:, i].sum(), 1)
        recall = tp / max(cm[i, :].sum(), 1)
        print(f"{c}: precision={precision:.3f} recall={recall:.3f}")


def train():
    train_ds, val_ds, class_names = load_datasets()
    print("Classes:", class_names)
    model = build_model()
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                           restore_best_weights=True)],
    )
    evaluate(model, val_ds, class_names)
    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    plot_history(history)


def predict(image_path):
    class_names = sorted(
        d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))
    )
    model = models.load_model(MODEL_PATH)
    img = utils.load_img(image_path, target_size=IMG_SIZE)
    x = np.expand_dims(utils.img_to_array(img), 0)
    prob = float(model.predict(x, verbose=0)[0][0])
    label = class_names[1] if prob > 0.5 else class_names[0]
    conf = prob if prob > 0.5 else 1 - prob
    print(f"{image_path}: {label} ({conf:.1%} confidence)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vada Pav vs Burger classifier")
    parser.add_argument("--predict", metavar="IMAGE", help="classify one image")
    args = parser.parse_args()
    if args.predict:
        predict(args.predict)
    else:
        train()
