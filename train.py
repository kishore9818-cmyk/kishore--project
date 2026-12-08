"""Train the binary CNN described in the mini-project brief."""

import argparse
from pathlib import Path

import tensorflow as tf


IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["no", "yes"]


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("brain_mri"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("artifacts/brain_tumor_model.keras"))
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive integers")
    for class_name in CLASS_NAMES:
        if not (args.data_dir / class_name).is_dir():
            parser.error(f"Expected class folder: {args.data_dir / class_name}")

    common = {
        "directory": str(args.data_dir),
        "labels": "inferred",
        "label_mode": "binary",
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "batch_size": args.batch_size,
        "validation_split": 0.2,
        "seed": 42,
    }
    train_data = tf.keras.utils.image_dataset_from_directory(subset="training", **common)
    validation_data = tf.keras.utils.image_dataset_from_directory(subset="validation", **common)

    model = build_model()
    model.fit(train_data, epochs=args.epochs, validation_data=validation_data)
    loss, accuracy = model.evaluate(validation_data, verbose=0)
    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy:.1%}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved model to {args.output}")
    print("Class mapping: 0 = no tumor, 1 = tumor")


if __name__ == "__main__":
    main()
