"""Model builders. Every model takes RAW RGB float32 0..255 images of shape (img_size, img_size, 3);
scaling lives inside the model so the app only has to resize."""
import keras
from keras import layers

BASE_NAME = "mobilenetv2_base"


def build_baseline_cnn(num_classes, img_size=160):
    inputs = keras.Input((img_size, img_size, 3), name="image")
    x = layers.Rescaling(1 / 255.0)(inputs)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="baseline_cnn")


def build_mobilenetv2(num_classes, img_size=224, weights="imagenet"):
    """MobileNetV2 with a frozen base (stage 1). Call unfreeze_top_layers for fine-tuning."""
    base = keras.applications.MobileNetV2(
        include_top=False, weights=weights, input_shape=(img_size, img_size, 3), name=BASE_NAME)
    base.trainable = False
    inputs = keras.Input((img_size, img_size, 3), name="image")
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # MobileNetV2 expects [-1, 1]
    x = base(x, training=False)  # BN layers always run in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2")


def unfreeze_top_layers(model, n):
    """Make the last n layers of the MobileNetV2 base trainable, keeping BatchNorm frozen.
    Returns the number of trainable base layers. Recompile the model afterwards."""
    base = model.get_layer(BASE_NAME)
    base.trainable = True
    top = base.layers[-n:] if n > 0 else []
    for layer in base.layers:
        layer.trainable = layer in top and not isinstance(layer, layers.BatchNormalization)
    return sum(layer.trainable for layer in base.layers)


def build_augmentation(seed=None):
    """Training-only augmentation (applied in the tf.data pipeline, not saved in the model)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.1, seed=seed),
        layers.RandomZoom(0.15, seed=seed),
        layers.RandomContrast(0.1, seed=seed),
        layers.RandomBrightness(0.1, value_range=(0, 255), seed=seed),
    ], name="augmentation")
