from random import random
import soundfile as sf
import librosa
import torch
from torch.utils import data
import numpy as np
import random

# NOISY_DATABASE_TRAIN = '/mnt/data/wxl/SEtrain-plus/Datasets/DNS3/train_noisy'
# NOISY_DATABASE_VALID = '/mnt/data/wxl/SEtrain-plus/Datasets/DNS3/dev_noisy'
NOISY_DATABASE_TRAIN = '/mnt/data/wxl/VoiceBank-DEMAND/16k/train_noisy_28spk'
NOISY_DATABASE_VALID = '/mnt/data/wxl/VoiceBank-DEMAND/16k/val_noisy_28spk'


class DNS3Dataset(torch.utils.data.Dataset):
    def __init__(
            self,
            fs=16000,
            length_in_seconds=2,
            num_data_tot=10000,
            num_data_per_epoch=10000,
            random_start_point=True,
            train=True,
            noisy_dir=None,
            clean_dir=None
    ):
        if noisy_dir is None:
            if train:
                noisy_dir = '/mnt/data/wxl/VoiceBank-DEMAND/16k/train_noisy_28spk'
            else:
                noisy_dir = '/mnt/data/wxl/VoiceBank-DEMAND/16k/val_noisy_28spk'
        if clean_dir is None:
            clean_dir = noisy_dir.replace('noisy', 'clean')

        print(f"You are using this {'training' if train else 'validation'} data: {noisy_dir}")

        # 1. 找到所有noisy文件
        noisy_list = sorted(librosa.util.find_files(noisy_dir, ext='wav'))
        # 2. 过滤掉小于目标长度的音频
        min_len = int(length_in_seconds * fs)
        filtered_noisy = []
        filtered_clean = []
        for nfile in noisy_list:
            try:
                info = sf.info(nfile)
                if info.frames >= min_len:
                    filtered_noisy.append(nfile)
                    filtered_clean.append(nfile.replace('noisy', 'clean'))
            except Exception as e:
                print(f"Error reading {nfile}: {e}")

        self.noisy_database = filtered_noisy[:num_data_tot]
        self.clean_database = filtered_clean[:num_data_tot]
        self.L = min_len
        self.random_start_point = random_start_point
        self.fs = fs
        self.length_in_seconds = length_in_seconds
        self.num_data_per_epoch = num_data_per_epoch
        self.train = train

        self.sample_indices = None
        if self.train:
            self.sample_data_per_epoch()

    def sample_data_per_epoch(self):
        n = min(len(self.noisy_database), self.num_data_per_epoch)
        self.sample_indices = random.sample(range(len(self.noisy_database)), n)

    def pad_to_length(self, wav, target_length):
        if len(wav) >= target_length:
            return wav[:target_length]
        else:
            return np.pad(wav, (0, target_length - len(wav)), mode='constant')

    def __getitem__(self, idx):
        if self.train:
            file_idx = self.sample_indices[idx]
        else:
            file_idx = idx

        noisy_path = self.noisy_database[file_idx]
        clean_path = self.clean_database[file_idx]

        info = sf.info(noisy_path)
        total_len = info.frames
        target_len = self.L

        # 随机起点切片
        if self.random_start_point and total_len > target_len:
            max_start = total_len - target_len
            begin = np.random.randint(0, max_start + 1)
            noisy, _ = sf.read(noisy_path, dtype='float32', start=begin, stop=begin + target_len)
            clean, _ = sf.read(clean_path, dtype='float32', start=begin, stop=begin + target_len)
            real_len = target_len  # 经过过滤，必然够长
        else:
            noisy, _ = sf.read(noisy_path, dtype='float32', start=0, stop=target_len)
            clean, _ = sf.read(clean_path, dtype='float32', start=0, stop=target_len)
            real_len = min(total_len, target_len)

        noisy = self.pad_to_length(noisy, target_len)
        clean = self.pad_to_length(clean, target_len)
        return torch.from_numpy(noisy), torch.from_numpy(clean), real_len

    def __len__(self):
        if self.train:
            return len(self.sample_indices)
        else:
            return len(self.noisy_database)


if __name__ == '__main__':
    from tqdm import tqdm
    from omegaconf import OmegaConf

    config = OmegaConf.load('configs/cfg_train.yaml')

    train_dataset = DNS3Dataset(**config['train_dataset'])
    train_dataloader = data.DataLoader(train_dataset, **config['train_dataloader'])
    train_dataloader.dataset.sample_data_per_epoch()

    validation_dataset = DNS3Dataset(**config['validation_dataset'])
    validation_dataloader = data.DataLoader(validation_dataset, **config['validation_dataloader'])

    print(len(train_dataloader), len(validation_dataloader))

    for noisy, clean in tqdm(train_dataloader):
        print(noisy.shape, clean.shape)
        break
        # pass

    for noisy, clean in tqdm(validation_dataloader):
        print(noisy.shape, clean.shape)
        break
        # pass
