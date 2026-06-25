import numpy as np
from keras.utils import Sequence


# 添加高斯噪声
def add_gaussian_noise(signal, noise_factor=0.05):
    noise = np.random.normal(0, noise_factor, signal.shape)
    augmented_signal = signal + noise
    # 限制信号范围（避免数值溢出）
    augmented_signal = np.clip(augmented_signal, -1, 1)
    return augmented_signal


# 添加白噪声
def add_white_noise(signal, snr=0):
    # 计算信号功率
    signal_power = np.mean(signal**2)
    noise_power = signal_power / (10**(snr/10))
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    noisy_signal = signal + noise
    return noisy_signal


# 模拟传感器灵敏度变化或信号幅度波动
def random_scale(signal, scale_range=(0.8, 1.2)):
    scale_factor = np.random.uniform(*scale_range)
    augmented_signal = signal * scale_factor
    return augmented_signal


# 模拟信号的相位偏移
def random_shift(signal, max_shift=10):
    shift = np.random.randint(-max_shift, max_shift)
    augmented_signal = np.roll(signal, shift)
    return augmented_signal


# 如果信号长度允许，可随机裁剪或填充
def random_crop_and_pad(signal, target_length=250):
    current_length = signal.shape[1]
    if current_length < target_length:
        pad_length = target_length - current_length
        pad_left = np.random.randint(0, pad_length)
        pad_right = pad_length - pad_left
        augmented_signal = np.pad(signal, (pad_left, pad_right), 'constant')
    else:
        start = np.random.randint(0, current_length - target_length)
        augmented_signal = signal[start:start + target_length]
    return augmented_signal


# 在训练数据生成时动态应用增强，避免内存占用过高
def apply_augmentation(signal):
    # 顺序可调，组合增强
    signal = add_gaussian_noise(signal, noise_factor=0.05)
    signal = random_scale(signal, scale_range=(0.9, 1.1))
    signal = random_shift(signal, max_shift=5)
    return signal


class DataGenerator(Sequence):
    def __init__(self, x_set, y_set, batch_size=32, augment=True):
        self.x, self.y = x_set, y_set
        self.batch_size = batch_size
        self.augment = augment

    def __len__(self):
        return int(np.ceil(len(self.x) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_x = self.x[idx * self.batch_size: (idx + 1) * self.batch_size]
        batch_y = self.y[idx * self.batch_size: (idx + 1) * self.batch_size]

        if self.augment:
            batch_x = np.array([apply_augmentation(x) for x in batch_x])

        return batch_x, batch_y
