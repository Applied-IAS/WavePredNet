python main-4.py --mode train  --scale_in_use 4 --base_channel 16 \
    --downsample_scale 2 2 2 --exp baseline \
    --cos_restart --rot_aug --flip_aug --loss_list recon \
    --edge_normalize --pred_att_iter_num 3 --tendency_len 16 \
    --edge_list backward forward spatial  --t_period 300 --nepoch 300 \
    --eval_list psnr ssim lpips --shuffle_scale 2 --pos_len 4 --loss_list recon --top_k 0.04 --batch 1 \
    --dataset satellite --resume ./results-4/satellite/ours_graph/baseline_05-13_09-33/best_psnr_4to5.pth --mode val \
    --long_term