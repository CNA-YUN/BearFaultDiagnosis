import matplotlib.pyplot as plt
import numpy as np
import scipy.signal
import seaborn as sns
import xgboost as xgb
from keras import Model
from keras.models import load_model
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

from evaluate import F1Score
from generate_data import Data_48


def plot_spectrogram(signal, sampling_rate=48000):
    """绘制信号频谱图"""
    plt.figure(figsize=(10, 4))
    plt.specgram(signal, Fs=sampling_rate, cmap='viridis')
    plt.title("Spectrogram of Vibration Signal")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="Intensity")
    plt.show()


def plot_confusion_matrix(true, pred):
    """生成混淆矩阵热力图"""
    classes = ['N', 'IR0.178', 'IR0.356', 'IR0.534',
               'OR0.178', 'OR0.356', 'OR0.534',
               'BR0.178', 'BR0.356', 'BR0.534']  # 缩写：N=正常，IR=内圈，OR=外圈，BR=滚动体
    cm = confusion_matrix(true, pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes,
                yticklabels=classes,
                cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("True Label")
    # plt.title("Confusion Matrix")
    plt.xticks(rotation=45, ha='right')  # 倾斜标签避免重叠
    plt.yticks(rotation=0)

    # 添加分类准确率（对角线元素之和/总样本）
    # accuracy = np.trace(cm) / cm.sum()
    # accuracy = 0.9916
    # plt.text(9.5, -0.5, f'Accuracy: {accuracy:.2%}',
    #          fontsize=12, color='red', weight='bold')
    plt.show()
    # return plt.gcf()


def plot_confidence(prediction_probs):
    """显示预测概率的柱状图"""
    classes = ['N', 'IR0.178', 'IR0.356', 'IR0.534',
               'OR0.178', 'OR0.356', 'OR0.534',
               'BR0.178', 'BR0.356', 'BR0.534']  # 缩写：N=正常，IR=内圈，OR=外圈，BR=滚动体
    plt.figure(figsize=(10, 5))
    plt.bar(range(len(prediction_probs)), prediction_probs)
    plt.xticks(range(10),
               classes,
               rotation=45)
    plt.title("Prediction Confidence for Each Fault Type")
    plt.xlabel("Fault Type")
    plt.ylabel("Probability")
    # return plt.gcf()


def plot_3d_pca(features, labels):
    """PCA 3D可视化"""
    pca = PCA(n_components=3)
    embedded = pca.fit_transform(features)

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(embedded[:, 0], embedded[:, 1], embedded[:, 2],
                         c=labels, cmap='tab10')
    ax.set_title("3D PCA Feature Distribution")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    plt.colorbar(scatter)
    plt.show()
    return fig


def plot_features_importance(importance, names):
    """XGBoost特征重要性"""
    fig = plt.figure(figsize=(9, 6))
    sns.barplot(
        x=importance,
        y=names,
        palette=['#6c93f9'] * 10 + ['#ffd700'] + ['#8fbc8f'] * 10,  # MCNN蓝色，SVM黄色，RF绿色
        edgecolor='white'
    )

    # 美化设置
    plt.title('XGBoost Feature Importance (Stacking Secondary Features)', fontsize=14)
    plt.xlabel('Gain Importance (%)', fontsize=12)
    plt.ylabel('Feature Name', fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    return fig


def plot_attention_heatmap(my_model, x_test):
    """时序注意力特征热力图"""
    attention_model = Model(inputs=my_model.input, outputs=my_model.get_layer('attention_layer').output)
    attention_weights = attention_model.predict(x_test)

    # 绘制时序注意力热力图
    sample_index = 0  # 选择一个样本进行可视化
    fig = plt.figure(figsize=(12, 6))
    sns.heatmap(attention_weights[sample_index].T, cmap='viridis')
    plt.xlabel('Time Steps')
    plt.ylabel('Features')
    plt.title('Temporal Attention Heatmap')
    return fig


# 加载数据集
Data = Data_48()
data = Data.data
label = Data.label
lb = LabelBinarizer()
y = lb.fit_transform(label)
# 维纳滤波后标准化
data_wiener = scipy.signal.wiener(data, mysize=3)
data_normalized = (data_wiener - np.mean(data_wiener, axis=1, keepdims=True)) / np.std(data_wiener, axis=1,
                                                                                       keepdims=True)
# 降采样
data_samp = data_normalized[:, ::8]  # 确保形状为 (样本数, 250)
# 分割数据（无需提前增强）
X_train, X_test, y_train, y_test = train_test_split(data_samp, y, test_size=0.3, random_state=42)
# 加载模型
model = load_model('MCNN.h5', custom_objects={'F1Score': F1Score})
# 绘制混淆矩阵
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)
plot_confusion_matrix(y_true_classes, y_pred_classes)
# 绘制PCA
feature_extractor = Model(inputs=model.input, outputs=model.get_layer('lstm_2').output)
deep_features_train = feature_extractor.predict(X_train)
plot_3d_pca(deep_features_train, y_train.argmax(axis=1))
# 绘制时序注意力热力图
plot_attention_heatmap(model, X_train)
# 加载训练好的XGBoost模型
xgb_model = xgb.XGBClassifier()
xgb_model.load_model('attention_xgboost_model.bin')
# 绘制特征重要性
feature_importance = xgb_model.feature_importances_
feature_names = [f'MCNN_{i}' for i in range(10)] + [f'SVM_{i}' for i in range(10)] + [f'RF_{i}' for i in range(10)]
plot_features_importance(feature_importance, feature_names)
