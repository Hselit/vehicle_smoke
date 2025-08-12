from glob import glob

import numpy as np
import time

from keras import Sequential
from keras.applications import InceptionV3,ResNet50,MobileNetV3Small, InceptionResNetV2, VGG16, VGG19, Xception
from keras.models import Model
from keras.models import save_model
from keras.preprocessing.image import ImageDataGenerator
from keras.layers import Dense, Flatten
from keras.src.layers import Dropout

def create_model(model_name_r, input_shape=(224, 224, 3)):
    if model_name_r == 'InceptionV3':
        base_model = InceptionV3(input_shape = input_shape, weights = 'imagenet', include_top = False)
    elif model_name_r == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name_r == 'MobileNetV3Small':
        base_model = MobileNetV3Small(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name_r == 'InceptionResNetV2':
        base_model = InceptionResNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name_r == 'VGG16':
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name_r == 'VGG19':
        base_model = VGG19(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name_r == 'Xception':
        base_model = Xception(weights='imagenet', include_top=False, input_shape=input_shape)
    else:
        raise ValueError("Invalid model name")

    # Freeze convolutional layers
    for layer in base_model.layers:
        layer.trainable = False

    folders = glob(r'T:\Projects\Vehicle_Smoke\temp\train\*')

    x = Flatten()(base_model.output)
    x = Dense(2048, activation='relu')(x)
    x = Dense(128, activation='relu')(x)
    x = Dense(50, activation='sigmoid')(x)
    predictions = Dense(2, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions)


    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    #    model.load_weights(f'models/ITERATION 4/iteration_4_1/model_{model_name_r}_iteration4_1.h5')

    return model

    '''input_shape = (2048,)
    base_model = Sequential()
    base_model.add(Dense(2048, activation='relu', input_shape=input_shape))
    base_model.add(Dense(128, activation='relu'))
#    base_model.add(Dropout(0.5))
    base_model.add(Dense(50, activation='sigmoid'))
 #   base_model.add(Dropout(0.4))
    base_model.add(Dense(2, activation='sigmoid'))
    x = Flatten()(base_model.output)
    #prediction = base_model.add(Dense(len(folders), activation='softmax'))(x)
    prediction = Dense(len(folders), activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=prediction)'''



print("ITERATION 4 FIRST LOOP:")
iteration1_train_data_dir = 'T:\Projects\Vehicle_Smoke\\temp\\train'
iteration1_test_data_dir = 'T:\Projects\Vehicle_Smoke\\temp\\test'
# Image dimensions and batch size
img_size = (224, 224)
batch_size = 32

model_names = ['InceptionV3','ResNet50','MobileNetV3Small', 'InceptionResNetV2', 'VGG16', 'VGG19', 'Xception']

# Iterate through each model
for model_name in model_names:
    print(f"\nTraining {model_name}...")
    start = time.time()
    # Iteration 1: Initial training with 600 images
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

    model_iteration1 = create_model(model_name)

    train_datagen = ImageDataGenerator(rescale=1. / 255,
                                       zoom_range=0.2,
                                       shear_range=0.2,
                                       horizontal_flip=True)

    test_datagen = ImageDataGenerator(rescale=1. / 255)

    train_set = train_datagen.flow_from_directory(r'T:\Projects\Vehicle_Smoke\temp\train',
                                                  target_size=(224, 224),
                                                  batch_size=32,
                                                  class_mode='categorical')

    test_set = test_datagen.flow_from_directory(r'T:\Projects\Vehicle_Smoke\temp\test',
                                                target_size=(224, 224),
                                                batch_size=32,
                                                class_mode='categorical')

    fnames = test_set.filenames


    r = model_iteration1.fit_generator(train_set,
                            validation_data=test_set,
                            epochs=5,
                            steps_per_epoch=len(train_set),
                            validation_steps=len(test_set))

    print(f"Loss for {model_name} "+str(r.history['loss']))
    print(f"Validation Loss for {model_name} "+str(r.history['val_loss']))

    print(f"Accuracy for {model_name} "+str(r.history['accuracy']))
    print(f"Validation Accuracy for {model_name} "+str(r.history['val_accuracy']))

    y_pred = model_iteration1.predict(test_set)
    print(y_pred)

    model_iteration1.save('T:\Projects\Vehicle_Smoke\\temp\MODEL\\'+model_name+'.h5')

    final_pred = np.argmax(y_pred, axis=1)
    print(final_pred)
    for i, filename in enumerate(fnames):
        print(f"Image {i + 1}: {filename}")
        print("Predicted as :"+str(final_pred[i]))
    
    end = time.time()
    print(f"TIME TAKEN FOR EXECUTION OF THE MODEL {model_name}:"+str(end - start))

#WITH _0
#WITHOUT_1