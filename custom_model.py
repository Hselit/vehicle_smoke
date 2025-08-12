from keras.layers import Input, Conv2D, MaxPooling2D, AveragePooling2D, concatenate, Flatten, Dense
from keras import Model

def CustomModel(input_shape=(299, 299, 3), num_classes=1):
    # Input layer
    input_tensor = Input(shape=input_shape)

    # Stem module
    x = Conv2D(32, (3, 3), strides=(2, 2), activation='relu')(input_tensor)
    x = Conv2D(32, (3, 3), activation='relu')(x)
    x = Conv2D(64, (3, 3), activation='relu')(x)
    x = MaxPooling2D((3, 3), strides=(2, 2))(x)

    # Inception blocks
    x = CustomModelblock(x, filters=[64, 128, 128, 128, 192, 192], name='CustomModel3a')
    x = CustomModelblock(x, filters=[160, 256, 256, 256, 384, 384], name='CustomModel3b')
    x = MaxPooling2D((3, 3), strides=(2, 2))(x)

    x = CustomModelblock(x, filters=[192, 320, 320, 320, 448, 448], name='CustomModel4a')
    x = CustomModelblock(x, filters=[192, 384, 384, 384, 512, 512], name='CustomModel4b')
    x = CustomModelblock(x, filters=[256, 512, 512, 512, 512, 512], name='CustomModel4c')
    x = CustomModelblock(x, filters=[256, 512, 512, 512, 528, 528], name='CustomModel4d')
    x = CustomModelblock(x, filters=[256, 512, 512, 512, 832, 832], name='CustomModel4e')
    x = MaxPooling2D((3, 3), strides=(2, 2))(x)

    x = CustomModelblock(x, filters=[256, 512, 512, 512, 832, 832], name='CustomModel5a')
    x = CustomModelblock(x, filters=[384, 768, 768, 768, 1024, 1024], name='CustomModel5b')
    x = AveragePooling2D((7, 7))(x)

    # Fully connected layers
    x = Flatten()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dense(num_classes, activation='sigmoid')(x)

    model = Model(inputs=input_tensor, outputs=x, name='CustomModelv3')

    return model

def CustomModelblock(x, filters, name):
    # 1x1 convolutions
    conv1x1_1 = Conv2D(filters[0], (1, 1), activation='relu', name=name+'_1x1_1')(x)

    conv1x1_2 = Conv2D(filters[1], (1, 1), activation='relu', name=name+'_1x1_2')(x)
    conv3x3 = Conv2D(filters[2], (3, 3), activation='relu', padding='same', name=name+'_3x3')(conv1x1_2)

    conv1x1_3 = Conv2D(filters[3], (1, 1), activation='relu', name=name+'_1x1_3')(x)
    conv5x5 = Conv2D(filters[4], (5, 5), activation='relu', padding='same', name=name+'_5x5')(conv1x1_3)

    maxpool = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(x)
    conv1x1_4 = Conv2D(filters[5], (1, 1), activation='relu', name=name+'_1x1_4')(maxpool)

    # Concatenate the outputs
    CustomModelblock = concatenate([conv1x1_1, conv3x3, conv5x5, conv1x1_4], axis=-1, name=name+'_concat')

    return CustomModelblock

# Create InceptionV3 model
model = CustomModel()



from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator

# Set the path to your dataset
train_data_dir = 'T:\\Projects\\Vehicle_Smoke\\dataset\\DATASET4\\test\\iteration_4_1'
validation_data_dir = 'T:\\Projects\\Vehicle_Smoke\\dataset\\DATASET1\\test\\iteration_1_1'
test_data_dir = 'T:\\Projects\\Vehicle_Smoke\\dataset\\DATASET4\\test\\iteration_4_1'

# Set the image size and batch size
img_size = (299, 299)
batch_size = 32

# Data augmentation for the training set
train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

# Validation and test set should only be rescaled
validation_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

# Create data generators
train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)

validation_generator = validation_datagen.flow_from_directory(
    validation_data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)

test_generator = test_datagen.flow_from_directory(
    test_data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)


# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit_generator(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    epochs=1,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size
)

# Assuming you have already trained your model using model.fit()

# Evaluate the model on the validation set
val_loss, val_accuracy = model.evaluate(validation_generator)
print(f'Validation Loss: {val_loss}, Validation Accuracy: {val_accuracy}')

# Predict on the test set
predictions = model.predict(test_generator)
print(predictions)

# Assuming you have a binary classification task
# If you have more than two classes, modify accordingly

# Threshold for binary classification
threshold = 0.5

# Convert probabilities to class labels
predicted_classes = (predictions > threshold).astype(int)

# Get true labels from the test generator
true_labels = test_generator.classes

# Calculate accuracy on the test set
test_accuracy = (predicted_classes == true_labels)
print(f'Test Accuracy: {test_accuracy}')

# If you need probabilities for each class, use predictions directly
# For example, if you have two classes, you can access the probability of class 1 like this:
# class_1_probabilities = predictions[:, 1]


