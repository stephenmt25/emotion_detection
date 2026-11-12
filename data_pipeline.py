"""tf.data input pipeline for the UTKFace dataset."""

import argparse
import os

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

import config


def parse_function(filename, label):
    """Loads one image, resizes it and scales pixel values to [0, 1]."""
    image_string = tf.io.read_file(filename)
    image_decoded = tf.image.decode_jpeg(image_string, channels=3)
    image_resized = tf.image.resize(image_decoded, config.IMAGE_SIZE)
    image_normalized = image_resized / 255.0
    return image_normalized, label


def augment(image, label):
    """Training-time augmentation: random horizontal flip and brightness shift."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.2)
    return image, label


def load_labels(dataset_path):
    """
    Scans the dataset folder and reads each age label from the filename.

    UTKFace files are named `[age]_[gender]_[race]_[date&time].jpg`, so the
    label is the integer before the first underscore.

    Returns:
        pd.DataFrame: One row per image with `image_path` and `age` columns.
    """
    image_paths = []
    ages = []
    for filename in sorted(os.listdir(dataset_path)):
        try:
            age = int(filename.split('_')[0])
        except (ValueError, IndexError):
            # Ignore files that do not follow the naming convention
            continue
        image_paths.append(os.path.join(dataset_path, filename))
        ages.append(age)
    return pd.DataFrame({'image_path': image_paths, 'age': ages})


def create_datasets(dataset_path, batch_size):
    """
    Builds a complete data processing pipeline for the UTKFace dataset.

    Args:
        dataset_path (str): The path to the UTKFace dataset directory.
        batch_size (int): The batch size for the datasets.

    Returns:
        tuple: A tuple containing the training, validation, and testing datasets,
               and the sizes of each set.
    """
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"UTKFace dataset not found at '{dataset_path}'. Download it from "
            "https://susanqq.github.io/UTKFace/ and pass --dataset-path or set "
            "the UTKFACE_DIR environment variable."
        )

    df = load_labels(dataset_path)
    if df.empty:
        raise ValueError(f"No UTKFace-style image files found in '{dataset_path}'.")

    # Split into training (70%), validation (15%) and testing (15%) sets.
    train_df, test_val_df = train_test_split(
        df, test_size=0.3, random_state=config.RANDOM_SEED)
    val_df, test_df = train_test_split(
        test_val_df, test_size=0.5, random_state=config.RANDOM_SEED)

    def to_dataset(frame):
        return tf.data.Dataset.from_tensor_slices(
            (frame['image_path'].values, frame['age'].values))

    # Training pipeline: shuffle, decode, augment, batch, prefetch. Shuffling
    # the file paths (rather than decoded images) keeps the buffer small.
    train_ds = to_dataset(train_df)
    train_ds = train_ds.shuffle(buffer_size=len(train_df))
    train_ds = train_ds.map(parse_function, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size)
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    # Validation and test pipelines: decode, batch and prefetch only, in a
    # fixed order so predictions can be matched back to their labels.
    def eval_pipeline(frame):
        ds = to_dataset(frame)
        ds = ds.map(parse_function, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size)
        return ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    val_ds = eval_pipeline(val_df)
    test_ds = eval_pipeline(test_df)

    return train_ds, val_ds, test_ds, len(train_df), len(val_df), len(test_df)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Build the UTKFace datasets and print the split sizes.")
    parser.add_argument('--dataset-path', default=config.DATASET_PATH,
                        help="Path to the extracted UTKFace folder.")
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    _, _, _, train_count, val_count, test_count = create_datasets(args.dataset_path, args.batch_size)
    print(f"Training dataset size: {train_count}")
    print(f"Validation dataset size: {val_count}")
    print(f"Testing dataset size: {test_count}")
    print("Datasets created successfully.")
