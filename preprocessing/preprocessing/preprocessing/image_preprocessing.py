import tensorflow as tf

# -----------------------------
# SETTINGS
# -----------------------------

DATASET_PATH = "../DS_PROJECT"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.20


# -----------------------------
# LOAD TRAINING DATA
# -----------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=VALIDATION_SPLIT,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)


# -----------------------------
# LOAD VALIDATION DATA
# -----------------------------

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=VALIDATION_SPLIT,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)


# -----------------------------
# GET CLASS NAMES
# -----------------------------

class_names = train_dataset.class_names

print("Classes:")
print(class_names)

print("\nNumber of classes:", len(class_names))


# -----------------------------
# DATA AUGMENTATION
# -----------------------------

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1)
])


# -----------------------------
# PREPROCESS TRAINING DATA
# -----------------------------

def preprocess_train(image, label):

    image = tf.cast(image, tf.float32)
    image = image / 255.0

    image = data_augmentation(image, training=True)

    return image, label


# -----------------------------
# PREPROCESS VALIDATION DATA
# -----------------------------

def preprocess_validation(image, label):

    image = tf.cast(image, tf.float32)
    image = image / 255.0

    return image, label


train_dataset = train_dataset.map(
    preprocess_train,
    num_parallel_calls=tf.data.AUTOTUNE
)

validation_dataset = validation_dataset.map(
    preprocess_validation,
    num_parallel_calls=tf.data.AUTOTUNE
)


# -----------------------------
# IMPROVE PERFORMANCE
# -----------------------------

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    tf.data.AUTOTUNE
)


print("\nImage preprocessing completed!")