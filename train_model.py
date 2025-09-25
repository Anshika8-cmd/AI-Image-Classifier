import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os

# --- 1. DEFINE PATHS AND PARAMETERS ---
train_dir = './intel-image-dataset/seg_train/seg_train'
test_dir = './intel-image-dataset/seg_test/seg_test'

# Image parameters
IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# --- 2. PREPARE THE DATA (DATA AUGMENTATION) ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2 
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# --- 3. BUILD THE MODEL (TRANSFER LEARNING) ---
base_model = MobileNetV2(input_shape=(150, 150, 3),
                         include_top=False,
                         weights='imagenet')

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
predictions = Dense(6, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# --- 4. COMPILE THE MODEL ---
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# --- 5. TRAIN THE MODEL ---
print("\n--- Starting Model Training ---")
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator
)

# --- 6. SAVE THE TRAINED MODEL ---
model.save('intel_image_classifier.h5')
print("\n--- Training Complete! ---")
print("Model saved as intel_image_classifier.h5 in your project folder.")