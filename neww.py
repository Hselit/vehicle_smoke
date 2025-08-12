import os
import shutil
from glob import glob

import numpy as np
from keras import Model
from keras.models import load_model
from keras.preprocessing.image import ImageDataGenerator
from keras.preprocessing.image import load_img, img_to_array
from keras.src.applications import InceptionV3
from keras.preprocessing.image import ImageDataGenerator
from keras.layers import Input, Lambda, Dense, Flatten
from matplotlib import pyplot as plt

input_shape=(224, 224, 3)

iteration1_train_data_dir = 'dataset/DATASET1/train/iteration_1_2'
iteration1_test_data_dir = 'dataset/DATASET1/test/iteration_1_2'

base_model = InceptionV3(input_shape=input_shape, weights='imagenet', include_top=False)
# Freeze convolutional layers
for layer in base_model.layers:
    layer.trainable = False

folders = glob(r'dataset/DATASET1/train/iteration_1_2/*')

x = Flatten()(base_model.output)
prediction = Dense(len(folders), activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=prediction)

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.load_weights('models/ITERATION 1/iteration_1_1/model_InceptionV3_iteration1.h5')


img_size = (224, 224)
batch_size = 32

train_datagen_iteration1 = ImageDataGenerator(
    rescale=1. / 255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

train_generator_iteration1 = train_datagen_iteration1.flow_from_directory(
    iteration1_train_data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)
model_iteration1 = model

model_name='InceptionV3'

train_datagen = ImageDataGenerator(rescale=1. / 255,
                                   zoom_range=0.2,
                                   shear_range=0.2,
                                   horizontal_flip=True)

test_datagen = ImageDataGenerator(rescale=1. / 255)

train_set = train_datagen.flow_from_directory(r'dataset/DATASET1/train/iteration_1_2',
                                              target_size=(224, 224),
                                              batch_size=32,
                                              class_mode='categorical')

test_set = test_datagen.flow_from_directory(r'dataset/DATASET1/test/iteration_1_2',
                                            target_size=(224, 224),
                                            batch_size=32,
                                            class_mode='categorical')

r = model_iteration1.fit_generator(train_set,
                        validation_data=test_set,
                        epochs=5,
                        steps_per_epoch=len(train_set),
                        validation_steps=len(test_set))

print(f"Loss for {model_name} "+str(r.history['loss']))
print(f"Validation Loss for {model_name} "+str(r.history['val_loss']))

plt.plot(r.history['loss'], label='loss')
plt.plot(r.history['val_loss'], label='val_loss')
plt.legend()
plt.title(f"MODEL-{model_name}")
plt.show()
print(f"Accuracy for {model_name} "+str(r.history['accuracy']))
print(f"Validation Accuracy for {model_name} "+str(r.history['val_accuracy']))

plt.plot(r.history['accuracy'], label='accuracy')
plt.plot(r.history['val_accuracy'], label='val_accuracy')
plt.legend()
plt.title(f"MODEL-{model_name}")
plt.show()

y_pred = model_iteration1.predict(test_set)
print(y_pred)

final_pred = np.argmax(y_pred, axis=1)
print(final_pred)