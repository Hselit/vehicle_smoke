from glob import glob
import numpy as np
import time

from keras.applications import InceptionV3
from keras.models import Model
from keras.layers import Dense, Flatten
from keras.preprocessing.image import ImageDataGenerator

def create_model(input_shape=(224, 224, 3)):
    base_model = InceptionV3(input_shape=input_shape, weights='imagenet', include_top=False)

    # Freeze convolutional layers
    for layer in base_model.layers:
        layer.trainable = False

    # Add custom layers for binary classification
    x = Flatten()(base_model.output)
    x = Dense(2048, activation='relu')(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    return model

# Directory paths
train_data_dir = 'T:\Projects\Vehicle_Smoke\Dataset_new\\test'
test_data_dir = 'T:\Projects\Vehicle_Smoke\Dataset_new\\test'

# Image dimensions and batch size
img_size = (224, 224)
batch_size = 32

# Initialize model
model = create_model()

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1. / 255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
test_datagen = ImageDataGenerator(rescale=1. / 255)

# Flow training images in batches using train_datagen generator
train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)

# Flow validation images in batches using test_datagen generator
validation_generator = test_datagen.flow_from_directory(
    test_data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)

# Train model
start = time.time()
history = model.fit_generator(
    train_generator,
    steps_per_epoch=len(train_generator),
    epochs=5,
   class_weight={0: 1, 1: 1000} ,
    validation_data=validation_generator,
    validation_steps=len(validation_generator)
)
end = time.time()

# Save model
model.save('T:\Projects\Vehicle_Smoke\Models_new\\inceptionv3_binary.h5')

print("Training time:", end - start)
