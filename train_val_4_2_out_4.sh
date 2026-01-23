segment=4
multi_level=2
out=4
gpu_id=0

set_name='_'$segment$'_'$multi_level$'_'$'out_'$out
echo './checkpoints'$set_name

checkpoint_save_dir='./checkpoints'$set_name
echo "$checkpoint_save_dir"

log_file='training_logs'$set_name$'.txt'
echo $log_file

test_satellite='test_satellite'$set_name
echo $test_satellite

checkpoint_load_file='./checkpoints'$set_name$'/best_trained_file.pt'
echo $checkpoint_load_file

python train.py --dataset 'satellite' --train_data_dir '../FY4ABTSeq/train' \
--valid_data_dir '../FY4ABTSeq/val' --checkpoint_save_dir $checkpoint_save_dir \
--img_size 128 --img_channel 1 --memory_size 100 --short_len 2 --long_len 4 \
--out_len $out  --batch_size 64 --lr 0.001 \
--iterations 100000 --print_freq 1000 \
--hid_S 64 \
--hid_T 256 \
--N_S 4 \
--N_T 8 \
--groups 4 \ 
--in_channels 128 \
--out_channels $(expr 128 / $segment) \
--kernel 3 \
--baseWidth 32 \
--scale $segment \
--expansion $segment \
--blocks 4 \
--attention 1 \
--multi_level $multi_level \
--gpu_id $gpu_id \
--log_file $log_file 

python test.py \
--dataset 'satellite' --make_frame True \
--test_data_dir '../FY4ABTSeq/test' --test_result_dir './test_satellite'$test_satellite \
--checkpoint_load_file  $checkpoint_load_file \
--img_size 128 --img_channel 1 --memory_size 100 --short_len 2 \
--out_len $out --batch_size 1 \
--hid_S 64 \
--hid_T 256 \
--N_S 4 \
--N_T 8 \
--groups 4 \
--in_channels 128 \
--out_channels 32 \
--kernel 3 \
--baseWidth 32 \
--scale $segment \
--expansion $segment \
--blocks 4 \
--attention 1 \
--multi_level $multi_level \
--evaluate True