# import pysteps
from torch.utils.data import Dataset
import torch
import os
import cv2
from PIL import Image
from torchvision import transforms
import numpy as np
import time
import random
import json
from torch.utils.data import DataLoader
import numpy

padding_size = 100

def constant_padding(image):
        temp = image.unsqueeze(0)
        m = torch.nn.ReflectionPad2d((padding_size, padding_size, padding_size, padding_size))
        return m(temp).squeeze(0)

def crop_image(image, height_crop_size, width_crop_size):
        h, w = image.shape
        return image[height_crop_size:height_crop_size+730, width_crop_size:width_crop_size+1280]

train_seq_len = 2
pred_seq_len = 1
total_length = train_seq_len + pred_seq_len
from dataloader import Satellite_Whole

test_data_dir = '../FY4ABTSeq/test'
val = Satellite_Whole(test_data_dir, total_length, train=True)
test_loader = DataLoader(dataset=val, batch_size=1, shuffle=False, num_workers=1)


import os
from matplotlib.pyplot import imsave

def write_picture(dir, images):
    if not os.path.exists(dir):
        os.makedirs(dir)
    for idx, image in enumerate(images):
        cv2.imwrite(dir + str(idx) + '.png', image)

def write_picture_1(dir, images):
    if not os.path.exists(dir):
        os.makedirs(dir)
    for idx, image in enumerate(images):
        cv2.imwrite(dir + str(idx) + '.png', image)

def wrapper_test(pre_seq_len):
    for i_batch, batch_data in enumerate(test_loader):
        seq_images, seq_labels = batch_data[:,:train_seq_len], batch_data[:,train_seq_len:]
        print(seq_images.shape)
        print(seq_labels.shape)
        train = seq_images[0, :, 0, :, :]
        print(train.shape)
        pred = train[-1].unsqueeze(0).repeat(pre_seq_len, 1, 1)
        seq_labels = seq_labels[0,:,0,:,:].numpy()
        pred_images = pred.numpy()
        write_picture_1('./results_' + str(pred_seq_len) + '/' + 'groud_truth/' + str(i_batch) + '/', seq_labels)
        write_picture('./results_' + str(pred_seq_len) + '/' + 'pred/' + str(i_batch) + '/', pred_images)

wrapper_test(pred_seq_len)
