


# !pip install -U segmentation-models
# !pip install patchify
# !pip install --upgrade numpy scikit-learn

import os
import cv2
from matplotlib import pyplot as plt
import random
from PIL import Image
import numpy as np
from patchify import patchify
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from tensorflow import keras
import segmentation_models as sm
import tensorflow as tf

from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Conv2DTranspose
from keras.layers import concatenate, BatchNormalization, Dropout, Lambda

from keras import backend as K

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

#image shaping and patching 
os.environ["SM_FRAMEWORK"] = "tf.keras"
setting_patch = 256
applyminmax = MinMaxScaler()
data_set_image = []
data_set_mask = []
for category_image in ['images' , 'masks']:
  if category_image == 'images':
    ext_in_img = 'jpg'
  elif category_image == 'masks':
     ext_in_img = 'png'
  for id_in_Tile in range(1,8):
    for id_in_image in range(1,20):
      read_image = cv2.imread(f'{folder_dataset}/{My_dataset}/Tile {id_in_Tile}/{category_image}/image_part_00{id_in_image}.{ext_in_img}',1)
      if read_image is not None:
        if category_image == 'masks':
          read_image = cv2.cvtColor(read_image, cv2.COLOR_BGR2RGB)
        x_size = (read_image.shape[1]//setting_patch)*setting_patch
        y_size = (read_image.shape[0]//setting_patch)*setting_patch
        read_image = Image.fromarray(read_image)
        read_image = read_image.crop((0,0, x_size, y_size))
        read_image = np.array(read_image)
        imgs_patched = patchify(read_image, (setting_patch, setting_patch, 3), step=setting_patch)
        for i in range(imgs_patched.shape[0]):
          for j in range(imgs_patched.shape[1]):
            if category_image == 'images':
              every_img_patched = imgs_patched[i,j,:,:]
              every_img_patched = applyminmax.fit_transform(every_img_patched.reshape(-1, every_img_patched.shape[-1])).reshape(every_img_patched.shape)
              every_img_patched = every_img_patched[0]
              data_set_image.append(every_img_patched)
            elif category_image == 'masks':
              every_mask_patched = imgs_patched[i,j,:,:]
              every_mask_patched = every_mask_patched[0]
              data_set_mask.append(every_mask_patched)

#original image and mask visualization
data_set_image = np.array(data_set_image)
data_set_mask = np.array(data_set_mask)
img_random_id = random.randint(0, len(data_set_image))
plt.figure(figsize=(14,8))
plt.subplot(121)
plt.imshow(data_set_image[img_random_id])
plt.subplot(122)
plt.imshow(data_set_mask[img_random_id])

#RGB TO LABEL - PROCESS
building_class_1 = '#3C1098'
building_class_1 = building_class_1.lstrip('#')
building_class_1 = np.array(tuple(int(building_class_1[i:i+2], 16) for i in (0,2,4)))
land_class_2 = '#8429F6'
land_class_2 = land_class_2.lstrip('#')
land_class_2 = np.array(tuple(int(land_class_2[i:i+2], 16) for i in (0,2,4)))
road_class_3 = '#6EC1E4'
road_class_3 = road_class_3.lstrip('#')
road_class_3 = np.array(tuple(int(road_class_3[i:i+2], 16) for i in (0,2,4)))
vegetation_class_4 = '#FEDD3A'
vegetation_class_4 = vegetation_class_4.lstrip('#')
vegetation_class_4 = np.array(tuple(int(vegetation_class_4[i:i+2], 16) for i in (0,2,4)))
water_class_5 = '#E2A929'
water_class_5 = water_class_5.lstrip('#')
water_class_5 = np.array(tuple(int(water_class_5[i:i+2], 16) for i in (0,2,4)))
unlabelled_class_6 = '#9B9B9B'
unlabelled_class_6 = unlabelled_class_6.lstrip('#')
unlabelled_class_6 = np.array(tuple(int(unlabelled_class_6[i:i+2], 16) for i in (0,2,4)))

Creating_label = every_mask_patched
def converting_rgb_label(Creating_label):
  segmenting_label = np.zeros(Creating_label.shape, dtype=np.uint8)
  segmenting_label[np.all(Creating_label == water_class_5, axis=-1)] = 0
  segmenting_label[np.all(Creating_label == land_class_2, axis=-1)] = 1
  segmenting_label[np.all(Creating_label == road_class_3, axis=-1)] = 2
  segmenting_label[np.all(Creating_label == building_class_1, axis=-1)] = 3
  segmenting_label[np.all(Creating_label == vegetation_class_4, axis=-1)] = 4
  segmenting_label[np.all(Creating_label == unlabelled_class_6, axis=-1)] = 5
  segmenting_label = segmenting_label[:,:,0]
  return segmenting_label

collecting_labels = []
for i in range(data_set_mask.shape[0]):
  Creating_label = converting_rgb_label(data_set_mask[i])
  collecting_labels.append(Creating_label)
collecting_labels = np.array(collecting_labels)

collecting_labels = np.expand_dims(collecting_labels, axis=3)
img_random_id = random.randint(0, len(data_set_image))
classes_sum = len(np.unique(collecting_labels))


categorical_labels = to_categorical(collecting_labels, num_classes=classes_sum)
data_set_training = data_set_image

training_x, testing_x, training_y, testing_y = train_test_split(data_set_training, categorical_labels, test_size=0.15, random_state=100)

height_of_img = training_x.shape[1]
width_of_img = testing_x.shape[2]
channels_of_img = training_y.shape[3]
classes_sum = testing_y.shape[3]

#metrics calculation 
def IOU(value_true_y, value_predicted_y):
  flattening_y_true = K.flatten(value_true_y)
  flattening_y_pred = K.flatten(value_predicted_y)
  final_inters = K.sum(flattening_y_true * flattening_y_pred)
  coeff_final = (final_inters + 1.0) / (K.sum(flattening_y_true) + K.sum(flattening_y_pred) - final_inters + 1.0)
  return coeff_final

#coding the model
def model_u_net(n_classes=5, height_of_img=256, width_of_img=256, channels_of_img=1):
  all_inputs = Input((height_of_img, width_of_img, channels_of_img))
  inputs_source = all_inputs
  convul_1 = Conv2D(16, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(inputs_source)
  convul_1 = Dropout(0.2)(convul_1)
  convul_1 = Conv2D(16, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_1)
  pooling_1 = MaxPooling2D((2,2))(convul_1)

  convul_2 = Conv2D(32, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(pooling_1)
  convul_2 = Dropout(0.2)(convul_2)
  convul_2 = Conv2D(32, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_2)
  pooling_2 = MaxPooling2D((2,2))(convul_2)

  convul_3 = Conv2D(64, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(pooling_2)
  convul_3 = Dropout(0.2)(convul_3)
  convul_3 = Conv2D(64, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_3)
  pooling_3 = MaxPooling2D((2,2))(convul_3)

  convul_4 = Conv2D(128, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(pooling_3)
  convul_4 = Dropout(0.2)(convul_4)
  convul_4 = Conv2D(128, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_4)
  pooling_4 = MaxPooling2D((2,2))(convul_4)

  convul_5 = Conv2D(256, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(pooling_4)
  convul_5 = Dropout(0.2)(convul_5)
  convul_5 = Conv2D(256, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_5)

  up_convul_6 = Conv2DTranspose(128, (2,2), strides=(2,2), padding="same")(convul_5)
  up_convul_6 = concatenate([up_convul_6, convul_4])
  convul_6 = Conv2D(128, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(up_convul_6)
  convul_6 = Dropout(0.2)(convul_6)
  convul_6 = Conv2D(128, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_6)

  up_convul_7 = Conv2DTranspose(64, (2,2), strides=(2,2), padding="same")(convul_6)
  up_convul_7 = concatenate([up_convul_7, convul_3])
  convul_7 = Conv2D(64, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(up_convul_7)
  convul_7 = Dropout(0.2)(convul_7)
  convul_7 = Conv2D(64, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_7)

  up_convul_8 = Conv2DTranspose(32, (2,2), strides=(2,2), padding="same")(convul_7)
  up_convul_8 = concatenate([up_convul_8, convul_2])
  convul_8 = Conv2D(32, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(up_convul_8)
  convul_8 = Dropout(0.2)(convul_8)
  convul_8 = Conv2D(32, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_8)

  up_convul_9 = Conv2DTranspose(16, (2,2), strides=(2,2), padding="same")(convul_8)
  up_convul_9 = concatenate([up_convul_9, convul_1], axis=3)
  convul_9 = Conv2D(16, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(up_convul_9)
  convul_9 = Dropout(0.2)(convul_9)
  convul_9 = Conv2D(16, (3,3), activation="relu", kernel_initializer="he_normal", padding="same")(convul_9)

  final_outputs = Conv2D(n_classes, (1,1), activation="softmax")(convul_9)

  final_model = Model(inputs=[all_inputs], outputs=[final_outputs])
  return final_model

metrics = ["accuracy", IOU]

def fetching_model():
  return model_u_net(n_classes=classes_sum, height_of_img=height_of_img, width_of_img=width_of_img, channels_of_img=channels_of_img)

output_model = fetching_model()
weights = [0.1666, 0.1666, 0.1666, 0.1666, 0.1666, 0.1666]
cal_dice_loss = sm.losses.DiceLoss(class_weights = weights)
cal_focal_loss = sm.losses.CategoricalFocalLoss()
cal_total_loss = cal_dice_loss + (1 * cal_focal_loss)

#training the model - got errors and system compatibility issues while training the model :( 
saving_history_of_model = output_model.fit(training_x, training_y, batch_size=16, verbose=1, epochs=50, validation_data=(testing_x, testing_y), shuffle=False)

