import numpy as np
import scipy.signal
from keras.models import load_model
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

from DataEnhance import add_white_noise
from evaluate import F1Score
from generate_data import Data_48

# 加载模型
model = load_model('MCNN.h5', custom_objects={'F1Score': F1Score})

# 读取数据，生成独热编码标签
Data = Data_48()
data = Data.data
label = Data.label
y_encoded = LabelBinarizer().fit_transform(label)

# 维纳滤波后标准化
data_wiener = scipy.signal.wiener(data, mysize=3)
data_normalized = (data_wiener - np.mean(data_wiener, axis=1, keepdims=True)) / np.std(data_wiener, axis=1,
                                                                                       keepdims=True)

# 降采样
data_samp = data_normalized[:, ::8]  # 确保形状为 (样本数, 250)
# data_samp = data_wiener[:, ::8]
X_train, X_test, y_train, y_test = train_test_split(data_samp, y_encoded, test_size=0.3, random_state=42)

# 预测
# y_pred= model.predict(X_test)
# y_true = np.argmax(y_test, axis=1)
# y_pred = np.argmax(y_pred, axis=1)
# print("Classification Report:")
# print(classification_report(y_true, y_pred, digits=4))

# 测试时添加噪声(可选)
SNR = 16
X_test_noisy = add_white_noise(X_test, snr=SNR)  # SNR=0dB
y_pred_noisy = model.predict(X_test_noisy)
y_true_noisy = np.argmax(y_test, axis=1)
y_pred_noisy = np.argmax(y_pred_noisy, axis=1)
print("Classification Report: SNR = ", SNR, " dB")
print(classification_report(y_true_noisy, y_pred_noisy, digits=4))
