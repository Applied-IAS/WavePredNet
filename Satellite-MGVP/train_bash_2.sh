python main-2.py --mode train --scale_in_use 4 --base_channel 16 \
    --downsample_scale 2 2 2 --exp baseline \
    --cos_restart --rot_aug --flip_aug --loss_list recon \
    --edge_normalize --pred_att_iter_num 3 --tendency_len 16 \
    --edge_list backward forward spatial --t_period 300 --nepoch 50 \
    --eval_list psnr ssim lpips --logpath ./results-2/ --shuffle_scale 2 \
    --pos_len 4 --loss_list recon --top_k 0.04 --batch 256 --dataset satellite  --energy_save_mode --log --long_term