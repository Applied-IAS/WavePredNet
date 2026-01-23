import numpy as np
import os
from matplotlib.pyplot import imsave 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os.path as osp
import cv2
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--folder_path', type=str, default='./work_dirs-4/custom_exp/saved',
                    help='testing dataset (movingmnist or kth)')
parser.add_argument('--sample_path', type=str, default='./satellite_4',
help='testing dataset (movingmnist or kth)')
args = parser.parse_args()

for np_data in ['inputs', 'trues', 'preds']:
    temp = np.load(osp.join(args.folder_path, np_data + '.npy'))*255
    length = len(temp)
    for i in range(length):
        dir = osp.join(args.sample_path, np_data, str(i)) + '/'
        if not os.path.exists(dir):
            os.makedirs(dir)
        for idx, image in enumerate(temp[i]):
            cv2.imwrite(dir + str(1+idx) + '.png', np.squeeze(image))

        if not os.path.exists(dir + 'imsave'):
            os.makedirs(dir + 'imsave')
        for idx, image in enumerate(temp[i]):
            imsave(dir + 'imsave/' + str(1+idx) + '.png', np.squeeze(image), cmap='gray')

