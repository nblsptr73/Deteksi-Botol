import json
import os
import random
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow import keras
from tensorflow.keras import layers

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50
PATIENCE = 5


def load_coco_classification_split(split_name: str, class_names: list[str] | None = None):
    """Load images and single-label targets from a COCO-annotated split folder."""
    split_dir = BASE_DIR / split_name
    ann_path = split_dir / "_annotations.coco.json"

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Ignore supercategory id 0 (Roboflow parent category)
    valid_cats = sorted(
        [c for c in coco["categories"] if c["supercategory"] != "none"],
        key=lambda c: c["id"],
    )
    if class_names is None:
        class_names = [c["name"] for c in valid_cats]

    cat_id_to_idx = {c["id"]: class_names.index(c["name"]) for c in valid_cats}
    img_id_to_info = {img["id"]: img for img in coco["images"]}

    # Map image_id -> category_id (dataset has single class per annotated image)
    img_id_to_cat = {}
    for ann in coco["annotations"]:
        img_id_to_cat.setdefault(ann["image_id"], ann["category_id"])

    images = []
    labels = []
    skipped = []

    for img_id, img_info in img_id_to_info.items():
        if img_id not in img_id_to_cat:
            skipped.append(img_info["file_name"])
            continue
        img_path = split_dir / img_info["file_name"]
        if not img_path.exists():
            skipped.append(img_info["file_name"])
            continue

        with Image.open(img_path) as im:
            im = im.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
            images.append(np.asarray(im, dtype=np.float32))
        labels.append(cat_id_to_idx[img_id_to_cat[img_id]])

    X = np.stack(images, axis=0)
    y = np.asarray(labels, dtype=np.int32)
    return X, y, class_names, skipped


def build_simple_cnn(input_shape: tuple[int, int, int], num_classes: int) -> keras.Model:
    """Build a simple 4-block CNN classifier preserving spatial location."""
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Rescaling(1.0 / 255.0),
            layers.Conv2D(16, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Flatten(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="SimpleCNN_BottleDefect",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history: keras.callbacks.History, out_path: Path):
    """Plot and save training/validation accuracy and loss curves."""
    hist = history.history
    epochs_range = range(1, len(hist["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs_range, hist["accuracy"], label="Train Accuracy")
    axes[0].plot(epochs_range, hist["val_accuracy"], label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, hist["loss"], label="Train Loss")
    axes[1].plot(epochs_range, hist["val_loss"], label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path):
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("Loading datasets...")
    X_train, y_train, class_names, skipped_train = load_coco_classification_split("train")
    X_val, y_val, _, skipped_val = load_coco_classification_split("valid", class_names)
    X_test, y_test, _, skipped_test = load_coco_classification_split("test", class_names)

    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Train: {X_train.shape}, skipped: {len(skipped_train)}")
    print(f"Valid: {X_val.shape}, skipped: {len(skipped_val)} {skipped_val}")
    print(f"Test : {X_test.shape}, skipped: {len(skipped_test)}")

    model = build_simple_cnn((*IMG_SIZE, 3), len(class_names))
    model.summary()

    model_path = BASE_DIR / "best_simple_cnn.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print(f"\nStarting training (epochs={EPOCHS}, early_stopping patience={PATIENCE})...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
    )

    val_losses = history.history["val_loss"]
    best_epoch = int(np.argmin(val_losses)) + 1
    ran_epochs = len(val_losses)
    print(f"\nStopped after {ran_epochs} epochs. Best epoch: {best_epoch} (val_loss={min(val_losses):.4f})")

    # Evaluate on validation and test sets using restored best weights
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    test_acc_sk = accuracy_score(y_test, y_pred)
    test_f1_macro = f1_score(y_test, y_pred, average="macro")
    test_f1_weighted = f1_score(y_test, y_pred, average="weighted")
    report_str = classification_report(y_test, y_pred, target_names=class_names, digits=4)
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, digits=4, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)

    print(f"\nValidation -> loss: {val_loss:.4f}, accuracy: {val_acc:.4f}")
    print(f"Test       -> loss: {test_loss:.4f}, accuracy: {test_acc:.4f}, F1-macro: {test_f1_macro:.4f}")
    print("\nClassification Report (Test Set):")
    print(report_str)
    print("Confusion Matrix (Test Set):")
    print(cm)

    save_training_curves(history, BASE_DIR / "training_curves.png")
    save_confusion_matrix(cm, class_names, BASE_DIR / "confusion_matrix.png")

    results = {
        "seed": SEED,
        "img_size": list(IMG_SIZE),
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "epochs_ran": ran_epochs,
        "best_epoch": best_epoch,
        "class_names": class_names,
        "dataset_sizes": {
            "train": int(len(y_train)),
            "valid": int(len(y_val)),
            "test": int(len(y_test)),
            "skipped_valid": skipped_val,
        },
        "validation_metrics": {
            "loss": float(val_loss),
            "accuracy": float(val_acc),
        },
        "test_metrics": {
            "loss": float(test_loss),
            "accuracy": float(test_acc_sk),
            "f1_macro": float(test_f1_macro),
            "f1_weighted": float(test_f1_weighted),
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist(),
        },
    }

    with open(BASE_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nSaved artifacts:")
    print(f"- {model_path}")
    print(f"- {BASE_DIR / 'training_curves.png'}")
    print(f"- {BASE_DIR / 'confusion_matrix.png'}")
    print(f"- {BASE_DIR / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()
