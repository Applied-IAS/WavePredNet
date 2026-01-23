import pysteps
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
import argparse

padding_size = 20

def constant_padding(image):
        temp = image.unsqueeze(0)
        m = torch.nn.ReflectionPad2d((padding_size, padding_size, padding_size, padding_size))
        return m(temp).squeeze(0)

def crop_image(image, height_crop_size, width_crop_size):
        h, w = image.shape
        return image[height_crop_size:height_crop_size+128, width_crop_size:width_crop_size+128]

parser = argparse.ArgumentParser()
parser.add_argument('--test_data_dir', type=str, default='./FY4ABTSeq/test',
                    help='training dataset (movingmnist or kth)')
parser.add_argument('--output_dir', type=str, default='./results/',
                    help='training dataset (movingmnist or kth)')
parser.add_argument('--out_seq', type=int, default='4',
                    help='training dataset (movingmnist or kth)')

args = parser.parse_args()
train_seq_len = 2
pred_seq_len = args.out_seq
total_length = train_seq_len + pred_seq_len

from dataloader import Satellite_Whole
val = Satellite_Whole(args.test_data_dir, total_length, train=True)

test_loader = DataLoader(dataset=val, batch_size=1, shuffle=False, num_workers=1)
len(test_loader)

import os
from matplotlib.pyplot import imsave

def write_picture(dir, images):
    if not os.path.exists(dir):
        os.makedirs(dir)
    for idx, image in enumerate(images):
        image = crop_image(image, padding_size, padding_size)
        cv2.imwrite(dir + str(idx) + '.png', image)

def write_picture_1(dir, images):
    if not os.path.exists(dir):
        os.makedirs(dir)
    for idx, image in enumerate(images):
        cv2.imwrite(dir + str(idx) + '.png', image)

def wrapper_test():
    for i_batch, batch_data in enumerate(test_loader):
        seq_images, seq_labels = batch_data[:,:train_seq_len], batch_data[:,train_seq_len:]
        print(seq_images.shape)
        print(seq_labels.shape)
        train = seq_images[0, :, 0, :, :]
        print(train.shape)
        train = constant_padding(train)
        train = (train.numpy()).astype(numpy.uint8)
        v=pysteps.motion.lucaskanade.dense_lucaskanade(train)
        pred=pysteps.nowcasts.extrapolation.forecast(train[-1],v,timesteps=pred_seq_len)
        print(pred.shape)
        seq_labels = seq_labels[0,:,0,:,:].numpy()
        pred_images = pred
        write_picture_1(args.output_dir + 'groud_truth/' + str(i_batch) + '/', seq_labels)
        write_picture(args.output_dir + 'pred/' + str(i_batch) + '/', pred_images)

wrapper_test()
exit(0)

from skimage.measure import compare_ssim,compare_psnr, compare_mse
import os
import sys
import numpy as np
import cv2

path1 = './results/'
files = os.listdir(path1)
print(len(files))


import math

def calculate_psnr(img1, img2):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))


def calculate_ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def load_picture(dir, pre_seq_len):
    images = []
    for i in range(pre_seq_len):
        path = dir + '/' + str(i+1) + '.png'
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        images.append(img)
    return images

mse = 0
ssim = 0
psnr = 0
pre_seq_len = 16

for file in files:
    if os.path.isdir(path1+file):
        images1 = load_picture(path1 + file + '/pred/', pre_seq_len)
        images2 = load_picture(path1 + file + '/groud_truth/', pre_seq_len)
        for img1, img2 in zip(images1, images2):
            ssim += compare_ssim(img2, img1)
            psnr += compare_psnr(img2, img1)
            mse += compare_mse(img2, img1)
ssim = ssim / (len(files)*pre_seq_len)
psnr = psnr / (len(files)*pre_seq_len)
mse = mse / (len(files)*pre_seq_len)
mse_pixel = mse / (256*256)
print('ssim, psnr, mse, mse_pixel', ssim, psnr, mse, mse_pixel)

with open(sys.path[0] + '/score.txt', 'w') as f:
    f.write('ssim: ' + str(ssim) + '\n')
    f.write('psnr: ' + str(psnr) + '\n')
    f.write('mse: ' + str(mse) + '\n')
    f.write('mse_pixel: ' + str(mse_pixel) + '\n')