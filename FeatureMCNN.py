import numpy as np
from keras import Input, Model
from keras.callbacks import EarlyStopping
from keras.layers import Dense, Dropout, Reshape, LSTM
from keras.optimizers import Adam
from scipy import fftpack
from scipy import stats
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, LabelBinarizer

from generate_data import Data_48


# 特征提取（见步骤1）
def extract_features(signal, fs=48000):
    # 时域特征
    time_features = [
        np.mean(signal),  # 均值
        np.std(signal),  # 标准差
        np.max(signal) / np.mean(signal),  # 峰值因子
        stats.kurtosis(signal),  # 峰度
        stats.skew(signal),  # 偏度
        np.mean(signal) / np.sqrt(np.mean(signal ** 2)),  # 波形因子
        np.max(signal) / np.sqrt(np.mean(signal ** 2)),  # 脉冲因子
        (np.mean(signal ** 4) / np.mean(signal ** 2) ** 2) ** 0.5,  # 清晰度因子
        np.sqrt(np.mean(signal ** 2)),  # 均方根
        np.sum(np.abs(signal)),  # 绝对均值
        np.max(signal),  # 峰值
        np.min(signal),  # 谷值
        np.max(signal) - np.min(signal),  # 峰峰值
        np.sum(np.abs(signal[:50]) ** 2) / np.sum(np.abs(signal) ** 2)  # 前缘能量率
    ]

    # 频域特征
    n = len(signal)
    fft_vals = fftpack.fft(signal)
    freq = fftpack.fftfreq(n, d=1 / fs)
    fft_amplitude = np.abs(fft_vals)
    freq_features = [
        np.max(fft_amplitude),  # 最大频谱幅值
        np.mean(fft_amplitude),  # 平均频谱幅值
        np.var(fft_amplitude),  # 频谱方差
        np.sum(fft_amplitude[(freq > 500) & (freq < 1500)]) / np.sum(fft_amplitude)  # 500-1500Hz频段能量占比（根据轴承故障频率设定）
    ]
    return np.concatenate([time_features, freq_features])


# 加载数据（假设已通过Data类加载）
data = Data_48()
X_raw = data.data  # 形状：(样本数, 250)
y = data.label

# 提取特征
X_features = []
for sample in X_raw:
    features = extract_features(sample)
    X_features.append(features)
X_features = np.array(X_features)

# 标准化特征
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

# 转换标签为数值
# le = LabelEncoder()
# y_encoded = le.fit_transform(y)
le = LabelBinarizer()
y_encoded = le.fit_transform(y)

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.3, random_state=42
)


# 模型定义（见步骤3）
def FeatureBased_MCNN_LSTM(input_dim=18):
    input_layer = Input(shape=(input_dim,))
    x = Dense(64, activation='tanh')(input_layer)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='tanh')(x)
    x = Reshape((32, 1))(x)  # 模拟时序输入
    x = LSTM(30, return_sequences=True)(x)
    x = LSTM(15)(x)
    x = Dropout(0.5)(x)
    output = Dense(10, activation='softmax')(x)
    return Model(input_layer, output)


model = FeatureBased_MCNN_LSTM()
# model.compile(optimizer=Adam(0.001),
#               loss='sparse_categorical_crossentropy',
#               metrics=['accuracy'])
model.compile(optimizer=Adam(0.006),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
# 训练（见步骤4）
history = model.fit(
    X_train, y_train,
    batch_size=100,
    epochs=400,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=40, restore_best_weights=True)],
    verbose=1)

# 评估
y_pred = model.predict(X_test)
# print("Test Accuracy:", accuracy_score(y_test, y_pred.argmax(axis=1)))
# print("Classification Report:\n", classification_report(y_test, y_pred.argmax(axis=1), digits=4))
print("Test Accuracy:", accuracy_score(y_test.argmax(axis=1), y_pred.argmax(axis=1)))
print("Classification Report:\n", classification_report(y_test.argmax(axis=1), y_pred.argmax(axis=1), digits=4))
model.save('FeatureMCNN.h5')
