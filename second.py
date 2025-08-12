
'''import os
def count_images(directory):
    count = 0
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith((".jpg", ".jpeg", ".png", ".gif")):
                count += 1
    return count

directory = "dataset/DATASET1/test"
image_count = count_images(directory)
print(f"Number of images in {directory}: {image_count}")'''

'''
from keras.models import load_model
from keras.preprocessing.image import ImageDataGenerator,load_img
test_datagen = ImageDataGenerator(rescale=1. / 255)

model=load_model('models/model_InceptionV3_iteration1.h5')
import numpy as np

l=[23,31,60,69,112,126,128,131,142,176,197]
for i in l:
    image_path = 'dataset/DATASET1/test/selected_withPollution_1/blur_Pol_'+str(i)+'.jpg'  # Replace with the path to your image
    image = load_img(image_path, target_size=(224, 224))

    image_array = img_to_array(image)
    image_array = image_array / 255.0  # Normalize the pixel values
    image_array = np.expand_dims(image_array, axis=0)

      # Load the model
    predictions = model.predict(image_array)
    predicted_class = np.argmax(predictions[0])
    print(predictions)
    print("CLASS" + str(predicted_class))
    if predicted_class ==0:
        pre='with'
    else:
        pre='without'
    print(pre)

test_set = test_datagen.flow_from_directory(r'dataset/DATASET1/test/',
                                            target_size=(224, 224),
                                            batch_size=32,
                                            class_mode='categorical')

y_pred = model.predict(test_set)
len(y_pred)

y_pred = model.predict(test_set)
print(y_pred)
y_pred_fin = np.argmax(y_pred, axis=1)
print(y_pred_fin)


#with pollution class 0
#with pollution class 1'''