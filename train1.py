import os, math, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

# ====== Cấu hình ======
DATA_DIR = r"C:\Users\Lazycat\Documents\AI\CNN\vn_food\data"  # Thư mục data với cấu trúc: data_dir/class/images
CLASSES = ['bun bo', 'com tam', 'hu tieu', 'my quang', 'pho']
IMG_SIZE = 128                  # giảm cho nhẹ hơn
BATCH_SIZE = 32
EPOCHS = 30
SEED = 1337
AUTO = tf.data.AUTOTUNE
NUM_CLASSES = len(CLASSES)

# ====== Dataset loader ======
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    labels='inferred',
    label_mode='categorical',
    class_names=CLASSES,
    color_mode='rgb',
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=True,
    seed=SEED,
    validation_split=0.2,
    subset='training'
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    labels='inferred',
    label_mode='categorical',
    class_names=CLASSES,
    color_mode='rgb',
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=True,           # ✅ bật shuffle
    seed=SEED,              # giữ seed để train/val đồng bộ
    validation_split=0.2,
    subset='validation'
)

# ====== Data augmentation ======
data_aug = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1, fill_mode="nearest"),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
    layers.RandomContrast(0.25),
])

def train_map(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    images = data_aug(images)
    return images, labels

def val_map(images, labels):
    return tf.cast(images, tf.float32) / 255.0, labels

train_ds = train_ds.map(train_map, num_parallel_calls=AUTO).prefetch(AUTO)
val_ds   = val_ds.map(val_map,   num_parallel_calls=AUTO).prefetch(AUTO)

# ====== Model CNN từ đầu ======
def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    model = keras.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2,2),
        
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

model = build_cnn()
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print(model.summary())

# ====== Callbacks ======
callbacks = [
    keras.callbacks.ModelCheckpoint("vn_food_cnn.h5", monitor="val_loss", save_best_only=True),
]

# ====== Training ======
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# ====== Đánh giá ======
y_true = []
for _, y in val_ds:
    y_true.append(y.numpy())
y_true = np.concatenate(y_true, axis=0).argmax(axis=1)

y_pred = model.predict(val_ds).argmax(axis=1)

print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

print("\nConfusion matrix:")
print(confusion_matrix(y_true, y_pred))
