
import os
import gzip
import random
import numpy as np
import torch
import torch.utils.data as data
import cv2

def make_dataset(dataset_dir):
    frame_path = []
    for index, folder in enumerate(sorted(os.listdir(dataset_dir), key = cmp_to_key(model_name_compare))):
        clipsFolderPath = os.path.join(dataset_dir, folder)
        if not (os.path.isdir(clipsFolderPath)):
            continue
        frame_path.append([])
        for image in sorted(os.listdir(clipsFolderPath), key = cmp_to_key(model_name_compare)): 
            frame_path[index].append(os.path.join(clipsFolderPath, image))
            
    return frame_path

from torch.utils.data import Dataset
from functools import cmp_to_key

def model_name_compare(x, y):
    # print(x, y)
    x = deal_name(x)
    y = deal_name(y)
    if x < y:
        return -1
    elif x > y:
        return 1
    else:
        return 0

def deal_name(s):
    s = s.split('.')[0]
    return int(s)

class Satellite(Dataset):
    def __init__(self, dataset_dir, seq_len, train=True):
        self.frame_path = make_dataset(dataset_dir)
        self.seq_len = seq_len
        self.train = train
        self.clips = []
        for video_i in range(len(self.frame_path)):
            video_frame_num = len(self.frame_path[video_i])
            self.clips += [(video_i, t) for t in range(video_frame_num - seq_len + 1)] if train \
                else [(video_i, t * seq_len) for t in range(video_frame_num // seq_len)]

        self.mean = 0
        self.std = 1

    def __getitem__(self, idx):
        (video_idx, data_start) = self.clips[idx]
        sample = []
        for frame_range_i in range(data_start, data_start+self.seq_len):
            frame = cv2.imread(self.frame_path[video_idx][frame_range_i], cv2.IMREAD_GRAYSCALE)
            frame = np.expand_dims(frame, axis=0)
            frame = frame.astype(np.float32)
            frame = frame/255.0
            sample.append(frame)
        sample = np.array(sample)
        sample = torch.from_numpy(sample)
        return sample[:2,:,:,:], sample[2:,:,:,:]

    def __len__(self):
        return len(self.clips)



def load_data(
        batch_size, val_batch_size,  seq_len,
        data_root, num_workers):
    train_data_dir = '../FY4ABTSeq/train'
    test_data_dir = '../FY4ABTSeq/test'
    val_data_dir = '../FY4ABTSeq/val'

    train_set = Satellite(train_data_dir, seq_len, train=True)
    test_set = Satellite(test_data_dir, seq_len, train=True)
    val_set = Satellite(val_data_dir, seq_len, train=False)

    dataloader_train = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=1)
    dataloader_test = torch.utils.data.DataLoader(
        test_set, batch_size=val_batch_size, shuffle=False, pin_memory=True, num_workers=1)
    dataloader_validation = torch.utils.data.DataLoader(
        test_set, batch_size=val_batch_size, shuffle=False, pin_memory=True, num_workers=1)

    mean, std = 0, 1
    return dataloader_train, dataloader_validation, dataloader_test, mean, std