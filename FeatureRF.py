import numpy as np
from scipy import fftpack, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler

from generate_data import Data_48


# 特征提取函数（见步骤1）
def extract_features(signal, fs=48000):
    # 时域特征（论文Table 1）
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

    # 频域特征（论文Section 3.2）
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


# 数据加载
data = Data_48()
X_raw = data.data
y = data.label

# 转换标签
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 提取特征
X_features = np.array([extract_features(sample) for sample in X_raw])

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42)

# 随机森林模型
rf = RandomForestClassifier(random_state=42)
param_rf = {
    'n_estimators': [100, 200, 300, 400, 500],  # 树的数量
    'max_depth': [10, 20, 30],  # 树的最大深度
    'min_samples_leaf': [1, 2, 4],  # 叶子节点所需最小样本数
}
rf_grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_rf,
    cv=3,
    scoring='accuracy',
    verbose=2
)
rf_grid_search.fit(X_train, y_train)
print("RF Best Params:", rf_grid_search.best_params_)
best_rf = rf_grid_search.best_estimator_
y_pred_rf = best_rf.predict(X_test)
# print("RF Accuracy:", accuracy_score(y_test, y_pred_rf))
print("RF Report :\n", classification_report(y_test, y_pred_rf, digits=4))
