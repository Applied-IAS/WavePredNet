import numpy as np
from matplotlib.pyplot import imsave 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import lpips
import argparse
import numpy as np
import os
import cv2

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity
from skimage.metrics import mean_squared_error

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='movingmnist',
                    help='testing dataset (movingmnist or kth)')
parser.add_argument('--workers', type=int, default=4,
                    help='number of data loading workers')
parser.add_argument('--make_frame', type=bool, default=True,
                    help='whether to generate predicted frames')
parser.add_argument('--evaluate', type=bool, default=False,
                    help='whether to evaluate performance')
parser.add_argument('--gt_path', type=str, default='enter_the_path',
                    help='directory of test set')
parser.add_argument('--pred_path', type=str, default='enter_the_path',
                    help='directory of test set')
parser.add_argument('--name', type=str, default='enter_the_path',
                    help='directory of test set')
parser.add_argument('--test_data_dir', type=str, default='enter_the_path',
                    help='directory of test set')
parser.add_argument('--test_result_dir', type=str, default='./test_results',
                    help='directory for saving predicted frames')
parser.add_argument('--checkpoint_load_file', type=str, default='enter_the_path',
                    help='file path for loading checkpoint')

parser.add_argument('--img_size', type=int, default=128,
                    help='height and width of video frame')
parser.add_argument('--img_channel', type=int, default=1,
                    help='channel of video frame')
parser.add_argument('--memory_size', type=int, default=100,
                    help='memory slot size')
parser.add_argument('--short_len', type=int, default=10,
                    help='number of input short-term frames')
parser.add_argument('--out_len', type=int, default=4,
                    help='number of output predicted frames')

parser.add_argument('--batch_size', type=int, default=8,
                    help='mini-batch size')
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
if torch.cuda.is_available():
    print('cuda is here')
else:
    print('no cuda')
    
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
lpips_dist = lpips.LPIPS(net = 'alex').to(device)

mse = 0
psnr = 0
ssim = 0
lpips = 0

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def calculate_metrics(pred, gt, lpips_dist, args):
    with torch.no_grad():
        batch_size = pred.shape[0]
        multi_channel = True if args.img_channel > 1 else False

        pred = pred.cpu().numpy()
        pred = np.transpose(pred, [0,1,3,4,2])
        gt = gt.cpu().numpy()
        gt = np.transpose(gt, [0,1,3,4,2])

        mse_mean = np.zeros(args.out_len, dtype=pred.dtype)
        psnr_mean = np.zeros(args.out_len, dtype=pred.dtype)
        ssim_mean = np.zeros(args.out_len, dtype=pred.dtype)
        lpips_mean = np.zeros(args.out_len, dtype=pred.dtype)
        gt = gt.astype(dtype=pred.dtype)

        for frame_i in range(-args.out_len, 0):
            for batch_i in range(batch_size):
                gt_frame = gt[batch_i,frame_i,:,:,:]
                pred_frame = pred[batch_i,frame_i,:,:,:]
                if args.img_channel == 1:
                    gt_frame = np.squeeze(gt_frame)
                    pred_frame = np.squeeze(pred_frame)
                mse_mean[frame_i] += mean_squared_error(gt_frame, pred_frame)/batch_size
                psnr_mean[frame_i] += peak_signal_noise_ratio(gt_frame, pred_frame)/batch_size
                ssim_mean[frame_i] += structural_similarity(gt_frame, pred_frame, multichannel=multi_channel)/batch_size

            batch_gt = gt[:,frame_i,:,:,:]
            batch_pred = pred[:,frame_i,:,:,:]
            batch_gt = np.transpose(batch_gt, [0,3,1,2])
            batch_pred = np.transpose(batch_pred, [0,3,1,2])
            if args.img_channel == 1:
                batch_gt = np.repeat(batch_gt, 3, axis=1)
                batch_pred = np.repeat(batch_pred, 3, axis=1)
            batch_gt = torch.from_numpy(batch_gt).float().to('cuda')
            batch_pred = torch.from_numpy(batch_pred).float().to('cuda')
            lpips_mean[frame_i] += np.mean(lpips_dist(batch_gt, batch_pred).cpu().numpy())

        mse_mean *= args.img_size**2

        return mse_mean, psnr_mean, ssim_mean, lpips_mean

valid_mse, valid_psnr, valid_ssim, valid_lpips = AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()



mse_sum = [0.0]*args.out_len
psnr_sum = [0.0]*args.out_len
ssim_sum = [0.0]*args.out_len
lpips_sum = [0.0]*args.out_len

length = len(os.listdir(args.gt_path))
sample_numbers = length

for i in range(sample_numbers):
    preds = []
    gts = []
    for j in range(0, args.out_len):
        pred = cv2.imread(args.pred_path +  str(i)  + '/ground/' + str(j) + '.jpg', cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(args.gt_path +  str(i)  + '/pred/' + str(j) + '.jpg', cv2.IMREAD_GRAYSCALE)

        preds.append(pred)
        gts.append(gt)
    
    preds = torch.FloatTensor(preds).unsqueeze(0).unsqueeze(2) / 255
    gts = torch.FloatTensor(gts).unsqueeze(0).unsqueeze(2) / 255

    mse, psnr, ssim, lpips = calculate_metrics(preds, gts, lpips_dist, args)
    mse_sum += mse
    psnr_sum += psnr
    ssim_sum += ssim
    lpips_sum += lpips
    batch_size_current = 1
    valid_mse.update(np.mean(mse), batch_size_current)
    valid_psnr.update(np.mean(psnr), batch_size_current)
    valid_ssim.update(np.mean(ssim), batch_size_current)
    valid_lpips.update(np.mean(lpips), batch_size_current)

mse_sum = mse_sum / sample_numbers
psnr_sum = psnr_sum / sample_numbers
ssim_sum = ssim_sum / sample_numbers
lpips_sum = lpips_sum / sample_numbers

with open('./results_scores_' + args.name + '.txt', 'a') as f:
    print(','.join(list(map(str, mse_sum))), file=f)
    print(','.join(list(map(str, psnr_sum))), file=f) 
    print(','.join(list(map(str, ssim_sum))), file=f)
    print(','.join(list(map(str, lpips_sum))), file=f)
    print('mse: {:.3f}, psnr: {:.3f}, ssim: {:.3f}, lpips: {:.4f}'
                  .format(valid_mse.avg, valid_psnr.avg, valid_ssim.avg, valid_lpips.avg), file=f)

print('mse: {:.3f}, psnr: {:.3f}, ssim: {:.3f}, lpips: {:.4f}'
                  .format(valid_mse.avg, valid_psnr.avg, valid_ssim.avg, valid_lpips.avg))
