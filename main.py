'''import os
import random
import shutil

# Set the source directories
without_pollution_dir = 'dataset/DATASET4/withoutPollution'
with_pollution_dir = 'dataset/DATASET4/withPollution'

# Set the destination directories
train_dir = 'dataset/DATASET4/train'
test_dir = 'dataset/DATASET4/test'

# Create the train and test directories if they don't exist
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Set the number of images to select from each folder
num_images_per_folder = 226

# Get the list of folders in the withoutPollution directory
folders = os.listdir(without_pollution_dir)

# Randomly select images from each folder in withoutPollution directory
selected_images_without_pollution = []
for folder in folders:
    folder_path = os.path.join(without_pollution_dir, folder)
    images = random.sample(os.listdir(folder_path), num_images_per_folder)
    for image in images:
        image_path = os.path.join(folder_path, image)
        selected_images_without_pollution.append(image_path)

# Randomly select images from each folder in withPollution directory
selected_images_with_pollution = []
for folder in folders:
    folder_path = os.path.join(with_pollution_dir, folder)
    images = random.sample(os.listdir(folder_path), num_images_per_folder)
    for image in images:
        image_path = os.path.join(folder_path, image)
        selected_images_with_pollution.append(image_path)

# Randomly shuffle the selected images
random.shuffle(selected_images_without_pollution)
random.shuffle(selected_images_with_pollution)

# Calculate the number of images for train and test directories
num_train_images = int(len(selected_images_without_pollution) * 0.9)
num_test_images = len(selected_images_without_pollution) - num_train_images

# Create the train directories for selected_withoutPollution and selected_withPollution
selected_without_pollution_train_dir = os.path.join(train_dir, 'selected_withoutPollution_4')
selected_with_pollution_train_dir = os.path.join(train_dir, 'selected_withPollution_4')
os.makedirs(selected_without_pollution_train_dir, exist_ok=True)
os.makedirs(selected_with_pollution_train_dir, exist_ok=True)

# Copy the selected images to the train directories
for i in range(num_train_images):
    shutil.move(selected_images_without_pollution[i], selected_without_pollution_train_dir)
    shutil.move(selected_images_with_pollution[i], selected_with_pollution_train_dir)

# Create the test directories for selected_withoutPollution and selected_withPollution
selected_without_pollution_test_dir = os.path.join(test_dir, 'selected_withoutPollution_4')
selected_with_pollution_test_dir = os.path.join(test_dir, 'selected_withPollution_4')
os.makedirs(selected_without_pollution_test_dir, exist_ok=True)
os.makedirs(selected_with_pollution_test_dir, exist_ok=True)

# Copy the selected images to the test directories
for i in range(num_train_images, num_train_images + num_test_images):
    shutil.move(selected_images_without_pollution[i], selected_without_pollution_test_dir)
    shutil.move(selected_images_with_pollution[i], selected_with_pollution_test_dir)


# Get the list of image files in the train/with directory
with_image_files = [file for file in os.listdir(selected_with_pollution_train_dir) if file.endswith(".jpg")]

# Get the list of image files in the train/without directory
without_image_files = [file for file in os.listdir(selected_without_pollution_train_dir) if file.endswith(".jpg")]

# Count the total number of images for each category
total_with_images = len(with_image_files)
total_without_images = len(without_image_files)
print("ITERATION 4 FIRST LOOP")
print("TRAINING:\n")
print("TOTAL IMAGES TAKEN FOR WITH POLLUTION TRAINING:"+str(total_with_images))
print("TOTAL IMAGES TAKEN FOR WITHOUT POLLUTION TRAINING:"+str(total_without_images))

with_test_image_files = [file for file in os.listdir(selected_with_pollution_test_dir) if file.endswith(".jpg")]

# Get the list of image files in the train/without directory
without_test_image_files = [file for file in os.listdir(selected_without_pollution_test_dir) if file.endswith(".jpg")]

total_with_test_images = len(with_test_image_files)
total_without_test_images = len(without_test_image_files)

print("TESTING:\n")
print("TOTAL IMAGES TAKEN FOR WITH POLLUTION TESTING:"+str(total_with_test_images))
print("TOTAL IMAGES TAKEN FOR WITHOUT POLLUTION TESTING:"+str(total_without_test_images))

'''

import os
import random
import shutil

# Set the paths to the train and test directories
train_dir = 'T:\Projects\Vehicle_Smoke\\temp\\train'
test_dir = "T:\Projects\Vehicle_Smoke\\temp\\test"

# Set the paths to the with and without directories within the train and test directories
#train_with_dir = os.path.join(train_dir, "selected_withPollution_4")
train_without_dir = os.path.join(train_dir, "selected_withoutPollution")
#test_with_dir = os.path.join(test_dir, "selected_withPollution_4")
test_without_dir = os.path.join(test_dir, "selected_withoutPollution")

# Get the list of image files in the train/with directory
#with_image_files = [file for file in os.listdir(train_with_dir) if file.endswith(".jpg")]

# Get the list of image files in the train/without directory
without_image_files = [file for file in os.listdir(train_without_dir) if file.endswith(".jpg")]

# Count the total number of images for each category
#total_with_images = len(with_image_files)
total_without_images = len(without_image_files)
print("ITERATION 4 THIRD LOOP")
print("TRAINING:\n")
#print("TOTAL IMAGES TAKEN FOR WITH POLLUTION TRAINING:"+str(total_with_images))
print("TOTAL IMAGES TAKEN FOR WITHOUT POLLUTION TRAINING:"+str(total_without_images))
# Calculate the number of images to move to the test directory for each category
#num_with_images_to_move = int(total_with_images * 0.1)
num_without_images_to_move = int(total_without_images * 0.1)

# Randomly select the images to move for each category
#with_images_to_move = random.sample(with_image_files, num_with_images_to_move)
without_images_to_move = random.sample(without_image_files, num_without_images_to_move)

'''# Move the selected images from the train/with directory to the test/with directory
for image in with_images_to_move:
    src = os.path.join(train_with_dir, image)
    dst = os.path.join(test_with_dir, image)
    shutil.move(src, dst)
'''
# Move the selected images from the train/without directory to the test/without directory
for image in without_images_to_move:
    src = os.path.join(train_without_dir, image)
    dst = os.path.join(test_without_dir, image)
    shutil.move(src, dst)

#with_test_image_files = [file for file in os.listdir(test_with_dir) if file.endswith(".jpg")]

# Get the list of image files in the train/without directory
without_test_image_files = [file for file in os.listdir(test_without_dir) if file.endswith(".jpg")]

#total_with_test_images = len(with_test_image_files)
total_without_test_images = len(without_test_image_files)

print("TESTING:\n")
#print("TOTAL IMAGES TAKEN FOR WITH POLLUTION TESTING:"+str(total_with_test_images))
print("TOTAL IMAGES TAKEN FOR WITHOUT POLLUTION TESTING:"+str(total_without_test_images))