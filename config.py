"""Shared settings for the age-estimation pipeline."""

import os

# Location of the extracted UTKFace folder. Override with the UTKFACE_DIR
# environment variable or the --dataset-path flag on any script.
DATASET_PATH = os.environ.get("UTKFACE_DIR", "UTKFace")

# Where the trained model and generated plots are written.
OUTPUT_DIR = "outputs"
MODEL_FILENAME = "age_estimator_final.keras"

IMAGE_SIZE = (128, 128)
INPUT_SHAPE = (*IMAGE_SIZE, 3)
BATCH_SIZE = 32

# Phase 1: train the regression head on top of the frozen ResNet50V2 base.
EPOCHS_PHASE_1 = 10
# Phase 2: unfreeze the whole network and fine-tune at a low learning rate.
EPOCHS_PHASE_2 = 15
FINE_TUNE_LEARNING_RATE = 1e-5

RANDOM_SEED = 42
