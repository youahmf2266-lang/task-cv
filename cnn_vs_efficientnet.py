"""
CNN vs EfficientNetB0 - Image Classification
===========================================

Dataset: Intel Image Classification (Kaggle)
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

Expected dataset structure:
intel-image-classification/
    seg_train/
        seg_train/
            buildings/
            forest/
            glacier/
            mountain/
            sea/
            street/
    seg_test/
        seg_test/
            buildings/
            forest/
            glacier/
            mountain/
            sea/
            street/

Install:
    pip install tensorflow numpy matplotlib scikit-learn

Run:
    python cnn_vs_efficientnet.py

Optional:
    python cnn_vs_efficientnet.py --data_dir "C:/path/to/intel-image-classification" --epochs 15

The script trains:
1. A custom CNN from scratch.
2. EfficientNetB0 pretrained on ImageNet (feature extraction).

Both models use the same train/validation/test split and image size.
Results, plots, reports, and saved models are written to the outputs/ folder.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)


# --------------------------- Configuration ---------------------------

SEED = 42
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
DEFAULT_EPOCHS = 15
AUTOTUNE = tf.data.AUTOTUNE

CLASS_NAMES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for more reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and compare a custom CNN with pretrained EfficientNetB0."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="intel-image-classification",
        help="Folder containing seg_train and seg_test.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs for each model.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help="Batch size.",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=IMG_SIZE[0],
        help="Square image size (e.g. 150).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory for models, plots, and reports.",
    )
    return parser.parse_args()


# --------------------------- Dataset ---------------------------

def load_datasets(data_dir: Path, img_size: int, batch_size: int):
    """Load train/validation/test datasets from directory structure."""
    train_dir = data_dir / "seg_train" / "seg_train"
    test_dir = data_dir / "seg_test" / "seg_test"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training folder not found: {train_dir}\n"
            "Download and extract the Intel Image Classification dataset, "
            "then pass its parent folder using --data_dir."
        )
    if not test_dir.exists():
        raise FileNotFoundError(
            f"Test folder not found: {test_dir}\n"
            "Expected seg_test/seg_test inside the dataset folder."
        )

    image_size = (img_size, img_size)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        shuffle=False,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )

    class_names = train_ds.class_names
    if len(class_names) != 6:
        print(f"Warning: expected 6 classes, found {len(class_names)}: {class_names}")

    # Cache/prefetch improves input-pipeline performance.
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


# --------------------------- Model 1: Custom CNN ---------------------------

def build_custom_cnn(num_classes: int, img_size: int) -> tf.keras.Model:
    """Build a CNN trained from random initialization."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(img_size, img_size, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),

            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="Custom_CNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# --------------------------- Model 2: EfficientNetB0 ---------------------------

def build_efficientnet(num_classes: int, img_size: int) -> tf.keras.Model:
    """
    Load EfficientNetB0 pretrained on ImageNet.
    The pretrained convolutional base is frozen for feature extraction.

    Keras EfficientNet includes its own input rescaling, so raw 0..255
    image tensors are passed to it without an extra Rescaling layer.
    """
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    # training=False keeps pretrained BatchNormalization layers in inference mode.
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="EfficientNetB0_TransferLearning")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# --------------------------- Training and Evaluation ---------------------------

def train_model(model, train_ds, val_ds, epochs: int, model_name: str, output_dir: Path):
    """Train a model and return its history and training duration."""
    print(f"\n{'=' * 65}\nTraining: {model_name}\n{'=' * 65}")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )
    training_seconds = time.time() - start_time

    print(f"{model_name} training time: {training_seconds:.2f} seconds")
    return history, training_seconds


def collect_predictions(model, dataset):
    """Return true labels, predicted labels, and prediction probabilities."""
    y_true = np.concatenate([labels.numpy() for _, labels in dataset], axis=0)
    probabilities = model.predict(dataset, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    return y_true, y_pred, probabilities


def evaluate_model(model, test_ds, class_names, model_name: str):
    """Evaluate test performance and calculate weighted classification metrics."""
    print(f"\nEvaluating {model_name}...")
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    y_true, y_pred, probabilities = collect_predictions(model, test_ds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
    }

    print(f"\n{model_name} results:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            zero_division=0,
        )
    )

    return metrics, y_true, y_pred, probabilities


# --------------------------- Plots and Reports ---------------------------

def plot_training_history(history, model_name: str, output_dir: Path):
    """Save accuracy and loss curves."""
    safe_name = model_name.lower().replace(" ", "_")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Training Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title(f"{model_name} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.history["loss"], label="Training Loss")
    axes[1].plot(history.history["val_loss"], label="Validation Loss")
    axes[1].set_title(f"{model_name} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / f"{safe_name}_training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, model_name: str, output_dir: Path):
    """Save a confusion matrix image."""
    safe_name = model_name.lower().replace(" ", "_")
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"{model_name} - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{safe_name}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_comparison(results: dict, training_times: dict, output_dir: Path):
    """Save a comparison chart and JSON summary."""
    comparison = {}
    for model_name, metrics in results.items():
        comparison[model_name] = {
            **metrics,
            "training_time_seconds": float(training_times[model_name]),
        }

    with open(output_dir / "comparison_results.json", "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4)

    metric_names = ["test_accuracy", "weighted_precision", "weighted_recall", "weighted_f1"]
    model_names = list(results.keys())

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    for index, model_name in enumerate(model_names):
        values = [results[model_name][metric] for metric in metric_names]
        ax.bar(x + (index - (len(model_names) - 1) / 2) * width, values,
               width, label=model_name)

    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Custom CNN vs EfficientNetB0 - Test Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    print("\n================ FINAL COMPARISON ================")
    for model_name in model_names:
        print(f"\n{model_name}")
        for metric, value in comparison[model_name].items():
            print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")

    best_model = max(model_names, key=lambda name: results[name]["test_accuracy"])
    print(f"\nHigher test accuracy in this run: {best_model}")
    print("See outputs/comparison_results.json for all measured results.")


# --------------------------- Main ---------------------------

def main():
    args = parse_args()
    set_seed()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("TensorFlow version:", tf.__version__)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))
    print("Dataset directory:", data_dir.resolve())

    train_ds, val_ds, test_ds, class_names = load_datasets(
        data_dir=data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
    )

    num_classes = len(class_names)
    print("Classes:", class_names)

    # Model 1: Custom CNN
    cnn = build_custom_cnn(num_classes, args.img_size)
    cnn.summary()

    cnn_history, cnn_time = train_model(
        cnn, train_ds, val_ds, args.epochs, "Custom CNN", output_dir
    )
    cnn.save(output_dir / "custom_cnn.keras")
    plot_training_history(cnn_history, "Custom CNN", output_dir)

    cnn_metrics, cnn_true, cnn_pred, _ = evaluate_model(
        cnn, test_ds, class_names, "Custom CNN"
    )
    plot_confusion_matrix(cnn_true, cnn_pred, class_names, "Custom CNN", output_dir)

    # Model 2: Pretrained EfficientNetB0
    efficientnet = build_efficientnet(num_classes, args.img_size)
    efficientnet.summary()

    eff_history, eff_time = train_model(
        efficientnet, train_ds, val_ds, args.epochs, "EfficientNetB0", output_dir
    )
    efficientnet.save(output_dir / "efficientnet_b0.keras")
    plot_training_history(eff_history, "EfficientNetB0", output_dir)

    eff_metrics, eff_true, eff_pred, _ = evaluate_model(
        efficientnet, test_ds, class_names, "EfficientNetB0"
    )
    plot_confusion_matrix(
        eff_true, eff_pred, class_names, "EfficientNetB0", output_dir
    )

    results = {
        "Custom CNN": cnn_metrics,
        "EfficientNetB0": eff_metrics,
    }
    training_times = {
        "Custom CNN": cnn_time,
        "EfficientNetB0": eff_time,
    }

    save_comparison(results, training_times, output_dir)

    print(f"\nDone. All outputs saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
