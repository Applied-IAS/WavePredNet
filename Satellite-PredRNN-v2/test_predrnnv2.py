from dataloader_satellite import load_data as load_satellite
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

batch_size = 24

in_len = 2
out_len = 4
seq_len = in_len + out_len

custom_training_config = {
    'pre_seq_length': in_len,
    'aft_seq_length': out_len,
    'total_length': seq_len,
    'batch_size': batch_size,
    'val_batch_size': 1,
    'epoch': 50,
    'lr': 0.001,   
    'metrics': ['mse', 'mae'],

    'ex_name': 'custom_exp',
    'dataname': 'custom',
    'in_shape': [2, 1, 128, 128],
}

custom_model_config = {
    'method' : 'PredRNNv2',
    'reverse_scheduled_sampling' : 1,
    'r_sampling_step_1' : 25000,
    'r_sampling_step_2' : 50000,
    'r_exp_alpha' : 5000,
    'scheduled_sampling' : 1,
    'sampling_stop_iter' : 50000,
    'sampling_start_value' : 1.0,
    'sampling_changing_rate' : 0.00002,
    'num_hidden' : '128,128,128,128',
    'filter_size' : 5,
    'stride' : 1,
    'patch_size' : 4,
    'layer_norm' : 0,
    'decouple_beta' : 0.1,
    'lr' : 1e-4,
    'batch_size' : 16,
    'sched' : 'cosine',
    'warmup_epoch' : 0
}

from openstl.api import BaseExperiment
from openstl.utils import create_parser

args = create_parser().parse_args([])
config = args.__dict__

config.update(custom_training_config)
config.update(custom_model_config)

train_data, test_data, val_data, _, _ = load_satellite(batch_size=batch_size, val_batch_size=1, seq_len = seq_len, data_root='', num_workers=4)

exp = BaseExperiment(args, dataloaders=(train_data, test_data, val_data))

args.test = True
import time

print('>'*35 + ' testing  ' + '<'*35)
start = time.time()
exp.test()
end = time.time()
runtime = end - start
with open("../runtime_log.txt", "a") as f:
    f.write(f"PredRNN-v2;Test runtime: {runtime:.4f} seconds\n")