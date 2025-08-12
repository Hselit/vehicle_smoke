import keras
import numpy as np
import matplotlib.pylab as plt
from keras.applications import InceptionV3,  MobileNetV3Small, InceptionResNetV2, VGG16, VGG19, Xception
import tensorflow as tf
IMAGE_SHAPE = (224, 224, 3)
image_generator = keras.preprocessing.image.ImageDataGenerator(rescale=1/255)
training_data='dataset/DATASET1/train'
training_image_data  = image_generator.flow_from_directory(training_data,target_size=IMAGE_SHAPE)
validation_data='dataset/DATASET1/test'
validation_image_data  = image_generator.flow_from_directory(validation_data,target_size=IMAGE_SHAPE)
class_names = sorted(training_image_data.class_indices.items(), key=lambda pair:pair[1])
class_names = np.array([key.title() for key, value in class_names])
print(class_names)
model_arch=InceptionV3(input_shape = IMAGE_SHAPE, weights = 'imagenet', include_top = False)
import tensorflow_hub as hub
feature_extractor_model = "https://tfhub.dev/google/tf2-preview/mobilenet_v2/feature_vector/4"
feature_extractor = hub.KerasLayer(feature_extractor_model, input_shape=(224, 224, 3), trainable=False)
model = keras.Sequential([feature_extractor])
for image_batch, label_batch in training_image_data:
  print("Image batch shape: ", image_batch.shape)
  print("Label batch shape: ", label_batch.shape)
  break
model_truck = keras.Sequential([feature_extractor ])
model_truck.add(keras.layers.Dense(2))
model_truck.summary()