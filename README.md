# Efficient Forecasting of Geostationary Infrared Brightness Temperature Sequences: A Benchmark and a Lightweight Model

This repository provides the **FY4ABT** dataset and corresponding **codes of baselines and WavePredNet for training and evaluation**. 

---

## Dataset Overview

The FY4ABT series datasets are constructed from FengYun-4A geostationary satellite. We combine the Full Disk data and REGC data to extract sequences with interval of 15 minutes.  

![The samples of REGC and DISK images for the 12-th
channel.](image.png)

![The detailed statistics of the 14-channel data produced by AGRI on the FengYun-4A meteorological satellite.](image-1.png)

Considering the GPU memory limitation, we crop $512 \times 512$-size parts and then down sample them to $128 \times 128$-size ones. Each sample is a sequence of grayscale images of size $128×128$ with interval of 1 hour.

---

### Dataset Directory Structure
```
FY4ABT/
├── test
│   ├── 0
│   │   ├── 0.jpg
│   │   ├── 1.jpg
│   │   ├── 2.jpg
│   │   ├── 3.jpg
│   │   ├── 4.jpg
│   │   └── 5.jpg
│   ├── 1
│   │   ├── 0.jpg
│   │   ├── 1.jpg
│   │   ├── 2.jpg
│   │   ├── 3.jpg
│   │   ├── 4.jpg
│   │   └── 5.jpg
│   └── 10
│       ├── 0.jpg
│       ├── 1.jpg
│       ├── 2.jpg
│       ├── 3.jpg
│       ├── 4.jpg
│       └── 5.jpg
│   └── ...
├── train
│   ├── 0
│   │   ├── 0.jpg
│   │   ├── 1.jpg
│   │   ├── 2.jpg
│   │   ├── 3.jpg
│   │   ├── 4.jpg
│   │   └── 5.jpg
│   ├── 1
│   │   ├── 0.jpg
│   │   ├── 1.jpg
│   │   ├── 2.jpg
│   │   ├── 3.jpg
│   │   ├── 4.jpg
│   │   └── 5.jpg
│   └── 10
│       ├── 0.jpg
│       ├── 1.jpg
│       ├── 2.jpg
│       ├── 3.jpg
│       ├── 4.jpg
│       └── 5.jpg
│   └── ...
└── val
    ├── 0
    │   ├── 0.jpg
    │   ├── 1.jpg
    │   ├── 2.jpg
    │   ├── 3.jpg
    │   ├── 4.jpg
    │   └── 5.jpg
    ├── 1
    │   ├── 0.jpg
    │   ├── 1.jpg
    │   ├── 2.jpg
    │   ├── 3.jpg
    │   ├── 4.jpg
    │   └── 5.jpg
    └── 10
        ├── 0.jpg
        ├── 1.jpg
        ├── 2.jpg
        ├── 3.jpg
        ├── 4.jpg
        └── 5.jpg
    └── ...
```

### Python Script for Loading Satellite BT Sequences

```
def model_name_compare(x, y):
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

    def __getitem__(self, idx):
        (video_idx, data_start) = self.clips[idx]
        sample = []
        for frame_range_i in range(data_start, data_start+self.seq_len):
            frame = cv2.imread(self.frame_path[video_idx][frame_range_i], cv2.IMREAD_GRAYSCALE)
            frame = np.expand_dims(frame, axis=0)
            frame = frame.astype(np.float32)
            frame = frame/255.0
            sample.append(frame)
        return sample

    def __len__(self):
        return len(self.clips)
```

Use the following commands, the data can be loaded for model training or validation.
```
train_dataset = Satellite(args.train_data_dir, seq_len=args.short_len+args.out_len, train=True)
trainloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)

# args.train_data_dir is the path of training dataset.
# seq_len is the length of the whole sequence that we set. 
```

### Dataset Samples
Due to file size limitations, we present partial samples here. The complete dataset is avaiable at zenodo https://zenodo.org/records/17577328. 

## Evaluation Benchmark
The experimental results and the codes of the baseline methods are provided in the corresponding directories. Notably, the baseline like SimVP is trained with a open-source framework OpenSTL. We sincerely appreciate the authors' valuable contributions. 

![alt text](image-2.png)

## Source Codes of WavePredNet

Run this command, the model will be trained and then is validated.

```
bash train_val_4_2_out_4.sh
```