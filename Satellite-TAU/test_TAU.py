from dataloader_satellite import load_data as load_satellite
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

batch_size = 48

in_len = 2
out_len = 4
seq_len = in_len + out_len

custom_training_config = {
    'pre_seq_length': in_len,
    'aft_seq_length': out_len,
    'total_length': in_len + out_len,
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
    'method': 'SimVP',
    'model_type': 'tau',
    'N_S': 4,
    'N_T': 8,
    'hid_S': 64,
    'hid_T': 256,
    'sched' : 'onecycle',
    "spatio_kernel_enc" : 3,
    "spatio_kernel_dec" : 3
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
    f.write(f"TAU;Test runtime: {runtime:.4f} seconds\n")