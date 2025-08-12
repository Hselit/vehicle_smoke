import os
import shutil

import numpy as np
from keras.models import load_model
from keras.preprocessing.image import ImageDataGenerator
from keras.preprocessing.image import load_img, img_to_array

labels = ['selected_withoutPollution_4', 'selected_withPollution_4']
labels = sorted(labels)

train_with_poll_dir = 'dataset/DATASET4/train/iteration_4_3/selected_withPollution_4'
train_without_poll_dir = 'dataset/DATASET4/train/iteration_4_3/selected_withoutPollution_4'

p_name = ['iv3', 'rn50', 'mnv3s', 'irnv2', 'vgg16', 'vgg19', 'xcep', 'proposed']

sevenModels = [load_model('models/ITERATION 4/iteration_4_2/model_InceptionV3_iteration4_2.h5'),
               load_model('models/ITERATION 4/iteration_4_2/model_ResNet50_iteration4_2.h5'),
               load_model('models/ITERATION 4/iteration_4_2/model_MobileNetV3Small_iteration4_2.h5'),
               load_model('models/ITERATION 4/iteration_4_2/model_InceptionResNetV2_iteration4_2.h5'),
               load_model('models/ITERATION 4/iteration_4_2/model_VGG16_iteration4_2.h5'),
               load_model('models/ITERATION 4/iteration_4_2/model_VGG19_iteration4_2.h5'),
               load_model('models/ITERATION 4/iteration_4_2/model_Xception_iteration4_2.h5')]

confidence = 0.7

confi_dict = {'twith_irnv2': 0, 'twithout_irnv2': 0, 'fwith_irnv2': 0, 'fwithout_irnv2': 0, 'twith_iv3': 0,
              'twithout_iv3': 0, 'fwith_iv3': 0, 'fwithout_iv3': 0, 'twith_mnv3s': 0, 'twithout_mnv3s': 0,
              'fwith_mnv3s': 0, 'fwithout_mnv3s': 0, 'twith_rn50': 0, 'twithout_rn50': 0, 'fwith_rn50': 0,
              'fwithout_rn50': 0, 'twith_vgg16': 0, 'twithout_vgg16': 0, 'fwith_vgg16': 0, 'fwithout_vgg16': 0,
              'twith_vgg19': 0, 'twithout_vgg19': 0, 'fwith_vgg19': 0, 'fwithout_vgg19': 0, 'twith_xcep': 0,
              'twithout_xcep': 0, 'fwith_xcep': 0, 'fwithout_xcep': 0, 'twith_proposed': 0, 'twithout_proposed': 0,
              'fwith_proposed': 0, 'fwithout_proposed': 0}
testPathList = []

directory = r"dataset\DATASET4\WithPollution"
for root, dirs, files in os.walk(directory):
    for file in files:
        testPathList.append(os.path.join(root, file))
print("With Pollution's Total Data:"+str(len(testPathList)))
len_test = len(testPathList)
no_img_with = len_test
directory = r"dataset\DATASET4\WithoutPollution"
for root, dirs, files in os.walk(directory):
    for file in files:
        testPathList.append(os.path.join(root, file))
print("Without Pollution's Total Data:"+str(len(testPathList)-len_test))
print("Total Data:")
print(len(testPathList))

test_datagen = ImageDataGenerator(rescale=1. / 255)
predictionsList, predictedClassList = [], []
poll_cnt, no_pol_cnt = 0, 0

cnt_loop = 0
for imgPath in testPathList:
    image = load_img(imgPath, target_size=(224, 224))
    cnt_loop += 1
    if cnt_loop <= no_img_with:
        a_no = 0
    else:
        a_no = 1
    image_array = img_to_array(image)
    image_array = image_array / 255.0  # Normalize the pixel values
    image_array = np.expand_dims(image_array, axis=0)
    # Load the model

    for model in sevenModels:
        predictions = model.predict(image_array)
        predicted_class = np.argmax(predictions[0])
        predictionsList.append(predictions[0][predicted_class])
        predictedClassList.append(predicted_class)

    for i in range(len(predictedClassList)):
        if a_no == 0 and predictedClassList[i] == 0:
            confi_dict['twith_'+p_name[i]] += 1
        elif a_no == 0 and predictedClassList[i] == 1:
            confi_dict['fwith_'+p_name[i]] += 1
        elif a_no == 1 and predictedClassList[i] == 0:
            confi_dict['fwithout_'+p_name[i]] += 1
        elif a_no == 1 and predictedClassList[i] == 1:
            confi_dict['twithout_'+p_name[i]] += 1

    print(predictedClassList)
    print(predictionsList)
    noZero = predictedClassList.count(0)
    noOne = predictedClassList.count(1)
    if noOne >= 5:
        finNo = 1
    elif noZero >= 5:
        finNo = 0
    else:
        finNo = "No"

    if finNo == "No":
        pass
    else:
        la = []
        index = 0
        for no in predictedClassList:
            if finNo == no:
                la.append(index)
            index += 1
        print("LA ", end=' ')
        print(la)
        cnt = 0
        for confi_index in la:
            print("INDEX "+str(confi_index))
            if confidence <= predictionsList[confi_index]:
                print(str(predictionsList[confi_index])+" CONFIDENCE SATISFIED")
                cnt += 1
        print(cnt)
        if cnt >= 5:
            print("SUCCESS")
            if finNo == 0:
                if cnt_loop <= no_img_with:
                    poll_cnt += 1
                    confi_dict['twith_' + p_name[7]] += 1
                    print(f"{imgPath} ---> MOVED TO WITH POLLUTION DIRECTORY")
                    shutil.move(imgPath, train_with_poll_dir)
                else:
                    confi_dict['fwithout_' + p_name[7]] += 1
                    print("WRONGLY DONE!!! moving to with but it should be without")
            if finNo == 1:
                if cnt_loop > no_img_with:
                    no_pol_cnt += 1
                    confi_dict['twithout_' + p_name[7]] += 1
                    print(f"{imgPath} -----> MOVED TO WITHOUT POLLUTION DIRECTORY")
                    shutil.move(imgPath, train_without_poll_dir)
                else:
                    confi_dict['fwith_' + p_name[7]] += 1
                    print("WRONGLY DONE!!! moving to without but it should be with")
        else:
            print("LEAVE IT")
    predictedClassList, predictionsList = [], []
    print(confi_dict)
    print(f"TOTAL MOVED CONTENT TO POLL={poll_cnt} AND NO_POLL={no_pol_cnt}")
print(f"TOTAL MOVED CONTENT TO POLL={poll_cnt} AND NO_POLL={no_pol_cnt}")

# conform
# WITHOUT --- 1
# WITH --- 0
