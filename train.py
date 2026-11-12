"""Two-phase training: frozen-base feature extraction, then full fine-tuning."""

import argparse
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf

import config
from data_pipeline import create_datasets
from model import build_model


def plot_history(mae, val_mae, phase_1_epochs, output_path):
    """Saves the training and validation MAE curves across both phases."""
    epochs = range(1, len(mae) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, mae, label='Training MAE')
    plt.plot(epochs, val_mae, label='Validation MAE')
    if 0 < phase_1_epochs < len(mae):
        plt.axvline(phase_1_epochs + 0.5, color='gray', linestyle='--', label='Fine-tuning starts')
    plt.xlabel('Epoch')
    plt.ylabel('Mean Absolute Error (years)')
    plt.title('Training and Validation MAE')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train the age estimator on UTKFace.")
    parser.add_argument('--dataset-path', default=config.DATASET_PATH,
                        help="Path to the extracted UTKFace folder.")
    parser.add_argument('--output-dir', default=config.OUTPUT_DIR,
                        help="Folder for the trained model and training plot.")
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
    parser.add_argument('--epochs-phase-1', type=int, default=config.EPOCHS_PHASE_1,
                        help="Epochs with the ResNet50V2 base frozen.")
    parser.add_argument('--epochs-phase-2', type=int, default=config.EPOCHS_PHASE_2,
                        help="Epochs of full-network fine-tuning.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    train_ds, val_ds, _, train_size, val_size, test_size = create_datasets(
        args.dataset_path, args.batch_size)
    print(f"Images - train: {train_size}, validation: {val_size}, test: {test_size}")

    model = build_model(config.INPUT_SHAPE)

    # Phase 1: only the regression head is trainable.
    print("--- Starting Phase 1 Training ---")
    history_phase1 = model.fit(
        train_ds,
        epochs=args.epochs_phase_1,
        validation_data=val_ds,
    )

    # Phase 2: unfreeze everything and re-compile with a lower learning rate so
    # the pre-trained weights are adjusted gently. The ResNet50V2 layers were
    # frozen individually in build_model, and `model.trainable = True` alone
    # does not reach them, so each layer is unfrozen explicitly.
    print("--- Starting Phase 2 Fine-Tuning ---")
    for layer in model.layers:
        layer.trainable = True
    trainable_params = sum(math.prod(w.shape) for w in model.trainable_weights)
    print(f"Trainable parameters: {trainable_params:,}")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config.FINE_TUNE_LEARNING_RATE),
                  loss='mean_absolute_error',
                  metrics=['mean_absolute_error'])

    total_epochs = args.epochs_phase_1 + args.epochs_phase_2
    history_phase2 = model.fit(
        train_ds,
        epochs=total_epochs,
        initial_epoch=args.epochs_phase_1,  # Continue from the end of phase 1
        validation_data=val_ds,
    )

    model_path = os.path.join(args.output_dir, config.MODEL_FILENAME)
    model.save(model_path)
    print(f"Model saved to {model_path}")

    mae = history_phase1.history['mean_absolute_error'] + history_phase2.history['mean_absolute_error']
    val_mae = history_phase1.history['val_mean_absolute_error'] + history_phase2.history['val_mean_absolute_error']
    plot_path = os.path.join(args.output_dir, 'training_history.png')
    plot_history(mae, val_mae, args.epochs_phase_1, plot_path)
    print(f"Training history plot saved to {plot_path}")


if __name__ == '__main__':
    main()
