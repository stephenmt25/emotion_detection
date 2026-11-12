"""ResNet50V2-based age regression model."""

from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model

import config


def build_model(input_shape):
    """
    Builds and compiles a regression model using ResNet50V2 as a base.

    Args:
        input_shape (tuple): The shape of the input images (height, width, channels).

    Returns:
        tf.keras.Model: The compiled Keras model.
    """
    # ImageNet-pretrained convolutional base, without its classification head.
    base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=input_shape)

    # Freeze the base so that phase 1 only trains the new regression head.
    base_model.trainable = False

    # Custom regression head: pooled features -> dropout -> single linear unit.
    head = base_model.output
    head = GlobalAveragePooling2D()(head)
    head = Dropout(0.5)(head)
    head = Dense(1, activation='linear')(head)

    model = Model(inputs=base_model.input, outputs=head)

    model.compile(optimizer='adam',
                  loss='mean_absolute_error',
                  metrics=['mean_absolute_error'])

    return model


if __name__ == '__main__':
    model = build_model(config.INPUT_SHAPE)
    model.summary()
