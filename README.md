<p align="center">
  <img src="assets/banner.png" alt="Age Estimation from Facial Images: transfer learning with ResNet50V2 on the UTKFace dataset" width="100%">
</p>

# Age Estimation from Facial Images

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)

A deep learning model that predicts a person's age from a single face photo. It takes a ResNet50V2 network pre-trained on ImageNet, swaps its classifier for a regression head, and trains it on the [UTKFace](https://susanqq.github.io/UTKFace/) dataset in two phases.

The project was built at Hochschule Furtwangen by **Stephen Thomas** and **Rashmi Hiregoudar**, and is written up as an IEEE-format paper: [Age Prediction with Deep Convolutional Neural Networks](paper/Age_Prediction_with_Deep_CNNs.pdf).

## At a glance

| | |
| --- | --- |
| **Task** | Regression: face image in, age in years out |
| **Model** | ResNet50V2 (ImageNet weights) with a pooling, dropout and single-unit linear head; 23.6M parameters |
| **Data** | UTKFace, about 23.7k face images labelled with ages from 0 to 116 |
| **Training** | 10 epochs with the base frozen, then 15 epochs fine-tuning the whole network |
| **Result** | Mean absolute error of **10.01 years** on the held-out test set in the original run, which predates [two bug fixes](#about-the-reported-numbers) |

## Results

The original run reached a test MAE of 10.01 years. Predictions follow true age, but with a wide spread:

<p align="center">
  <img src="assets/prediction_scatter.png" alt="Scatter plot of predicted age against true age on the test set" width="48%">
  <img src="assets/training_history.png" alt="Training and validation MAE per epoch" width="44%">
</p>

- **Mid-range ages are predicted best.** Most of the dataset sits between 20 and 40, and that is where the scatter is tightest.
- **Errors grow at both ends.** Infants and people over 70 are under-represented, and the model pulls them towards the middle.
- **The output is unbounded.** With a linear output unit the model can predict negative ages for babies. The paper shows one such case, a 1-year-old predicted at -1.05.
- **Validation MAE stops improving at epoch 10.** It settles at about 9.8 and stays flat through the whole fine-tuning phase.

Example test images with their true and predicted ages are in Fig. 5 of the [paper](paper/Age_Prediction_with_Deep_CNNs.pdf).

A 10-year error is a starting baseline rather than a finished age estimator, and the flat curve turned out to have a specific cause.

### About the reported numbers

The figures and the 10.01-year MAE come from the original project run described in the paper. Reviewing that run turned up two bugs in the training script. Both are visible in the training curve, and both are now fixed:

1. **Fine-tuning never unfroze the backbone.** The script set `model.trainable = True`, which does not reach the ResNet50V2 layers that were frozen one by one. Phase 2 therefore kept training only the 2,049-parameter head, at a learning rate 100 times lower than before. That is why validation MAE is flat from epoch 10 onward. Each layer is now unfrozen explicitly, and phase 2 trains 23.5M parameters.
2. **Every second epoch was cut short.** The script passed `steps_per_epoch` with a dataset that did not repeat. Under Keras 3 the data then runs out one batch into every second epoch, which is what causes the spikes in the training MAE. Every epoch now covers the full training set.

In effect, the reported model is a linear head on frozen ImageNet features. The fixed pipeline has been checked end to end on synthetic data, but it has not yet been re-trained on UTKFace, so updated results are still to come.

## How it works

```mermaid
flowchart LR
    A["Face image<br/>128 x 128 x 3"] --> B["ResNet50V2<br/>ImageNet weights"]
    B --> C["Global average<br/>pooling"]
    C --> D["Dropout<br/>0.5"]
    D --> E["Dense<br/>1 unit, linear"]
    E --> F(["Predicted age"])
```

| Layer | Output shape | Parameters |
| --- | --- | --- |
| ResNet50V2 base, classifier removed | 4 × 4 × 2048 | 23,564,800 |
| Global average pooling | 2048 | 0 |
| Dropout (0.5) | 2048 | 0 |
| Dense (linear) | 1 | 2,049 |

**Data pipeline.** Images are loaded with `tf.data`, resized to 128 × 128 and scaled to [0, 1]. The age label is read straight from the filename. Training images get a random horizontal flip and a random brightness shift; validation and test images are left untouched.

**Two-phase training.** Both phases use the Adam optimizer and mean absolute error as the loss.

| Phase | What trains | Learning rate | Epochs |
| --- | --- | --- | --- |
| 1. Feature extraction | Regression head only; ResNet50V2 base frozen | 1e-3 | 10 |
| 2. Fine-tuning | Every layer | 1e-5 | 15 |

Phase 1 lets the new head settle without disturbing the pre-trained features. Phase 2 then adjusts the whole network at a much lower learning rate. In the original run phase 2 did not take effect; see [about the reported numbers](#about-the-reported-numbers).

## Dataset

[UTKFace](https://susanqq.github.io/UTKFace/) contains over 20,000 face images labelled with age, gender and ethnicity. Only the age label is used here. The images are split 70 / 15 / 15 with a fixed seed: 16,577 for training, 3,552 for validation and 3,552 for testing.

<p align="center">
  <img src="assets/age_distribution.png" alt="Histogram of ages in the UTKFace dataset" width="75%">
</p>

The ages are far from evenly spread: there is a large peak in the late twenties, a second peak for infants, and very few images above 80.

UTKFace is available for non-commercial research use only, and its images are not included in this repository.

## Quick start

1. Clone the repository and install the dependencies, ideally in a virtual environment:

    ```bash
    git clone https://github.com/stephenmt25/age_detection.git
    cd age_detection
    pip install -r requirements.txt
    ```

2. Download the aligned and cropped faces from the [UTKFace page](https://susanqq.github.io/UTKFace/) and extract them to a folder named `UTKFace` in the repository root. To keep the data elsewhere, set the `UTKFACE_DIR` environment variable or pass `--dataset-path` to any script.

3. Optionally, preview nine random faces and the age histogram:

    ```bash
    python explore_data.py
    ```

4. Train the model. This runs both phases and writes `age_estimator_final.keras` and `training_history.png` to `outputs/`:

    ```bash
    python train.py
    ```

5. Evaluate on the test split. This prints the test MAE and writes `prediction_scatter.png` and `sample_predictions.png` to `outputs/`:

    ```bash
    python evaluate.py
    ```

Run any script with `--help` to see its options. For a quick end-to-end check, shorten training with `python train.py --epochs-phase-1 1 --epochs-phase-2 1`.

On Windows, TensorFlow 2.11 and later only uses the GPU under WSL2. Run natively, training falls back to the CPU and the fine-tuning phase is slow.

## Project structure

| File | Purpose |
| --- | --- |
| [`config.py`](config.py) | Image size, batch size, epochs, learning rate and default paths |
| [`data_pipeline.py`](data_pipeline.py) | Reads labels from filenames, splits the data and builds the `tf.data` pipelines |
| [`model.py`](model.py) | Builds and compiles the ResNet50V2 regression model |
| [`train.py`](train.py) | Runs the two training phases, saves the model and the training curve |
| [`evaluate.py`](evaluate.py) | Computes test MAE and plots predictions |
| [`explore_data.py`](explore_data.py) | Shows sample images and the age distribution |
| [`paper/`](paper/) | The project paper |

## Limitations and next steps

**Differences from the paper.** The paper describes 224 × 224 inputs scaled to [-1, 1] and saving the best checkpoint. This code uses 128 × 128 inputs scaled to [0, 1] and saves the model from the final epoch.

**Next steps:**

- Re-train with the [fixed training script](#about-the-reported-numbers) and report the new test MAE.
- Scale inputs to [-1, 1], which is what the ImageNet ResNet50V2 weights expect, and train at 224 × 224.
- Keep the checkpoint with the lowest validation MAE and stop early when it plateaus.
- Counter the age imbalance with re-sampling or loss weighting, so infants and older adults count for more.
- Constrain the output to a valid age range.
- Learn age jointly with gender and ethnicity, which UTKFace also labels.

## Paper and authors

**Age Prediction with Deep Convolutional Neural Networks** ([PDF](paper/Age_Prediction_with_Deep_CNNs.pdf))
Rashmi Hiregoudar and Stephen Thomas, Hochschule Furtwangen

## Acknowledgements

- UTKFace dataset: Z. Zhang, Y. Song and H. Qi, "Age Progression/Regression by Conditional Adversarial Autoencoder", CVPR 2017.
- ResNetV2: K. He, X. Zhang, S. Ren and J. Sun, "Identity Mappings in Deep Residual Networks", ECCV 2016.
