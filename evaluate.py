"""Evaluates the trained age estimator on the held-out test set."""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

import config
from data_pipeline import create_datasets


def plot_scatter(true_ages, predicted_ages, output_path):
    """Saves a predicted-vs-true scatter plot with the ideal y = x line."""
    plt.figure(figsize=(8, 8))
    plt.scatter(true_ages, predicted_ages, alpha=0.4, s=12)
    upper = max(true_ages.max(), predicted_ages.max())
    plt.plot([0, upper], [0, upper], color='gray', linestyle='--', label='Perfect prediction')
    plt.xlabel("True Age")
    plt.ylabel("Predicted Age")
    plt.title("True Age vs. Predicted Age")
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_samples(images, true_ages, predicted_ages, output_path):
    """Saves a 3x3 grid of test images labelled with true and predicted ages."""
    plt.figure(figsize=(10, 10))
    for i in range(min(9, len(images))):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i])
        plt.title(f"True: {true_ages[i]}, Pred: {predicted_ages[i]:.1f}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained age estimator on the UTKFace test split.")
    parser.add_argument('--dataset-path', default=config.DATASET_PATH,
                        help="Path to the extracted UTKFace folder.")
    parser.add_argument('--output-dir', default=config.OUTPUT_DIR,
                        help="Folder for the generated plots.")
    parser.add_argument('--model-path', default=None,
                        help="Trained model file (default: <output-dir>/%s)." % config.MODEL_FILENAME)
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    model_path = args.model_path or os.path.join(args.output_dir, config.MODEL_FILENAME)
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)

    # The split is seeded, so this is the same test set that train.py held out.
    print("Loading test dataset...")
    _, _, test_ds, _, _, test_size = create_datasets(args.dataset_path, args.batch_size)

    # The test dataset is not shuffled, so predictions line up with the labels.
    print(f"Generating predictions for {test_size} test images...")
    predicted_ages = model.predict(test_ds).flatten()
    true_ages = np.concatenate([labels.numpy() for _, labels in test_ds])

    mae = np.mean(np.abs(true_ages - predicted_ages))
    print(f"Final Test Mean Absolute Error: {mae:.2f} years")

    scatter_path = os.path.join(args.output_dir, "prediction_scatter.png")
    plot_scatter(true_ages, predicted_ages, scatter_path)
    print(f"Scatter plot saved to {scatter_path}")

    sample_images = next(iter(test_ds))[0].numpy()
    samples_path = os.path.join(args.output_dir, "sample_predictions.png")
    plot_samples(sample_images, true_ages, predicted_ages, samples_path)
    print(f"Sample predictions plot saved to {samples_path}")


if __name__ == '__main__':
    main()
