import base64
import io
import threading
import time
import webbrowser

import scipy
import xgboost as xgb

import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html
from dash.dependencies import Input, Output, State
from keras import Model
from keras.models import load_model
from plotly.subplots import make_subplots
from scipy.signal import wiener
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

from evaluate import F1Score
from generate_data import Data_48

# 加载预训练模型
model = load_model('ACNN.h5', custom_objects={'F1Score': F1Score})


def plot_3d_pca_plotly(features, labels):
    """Plotly 版本：3D PCA 可视化"""
    # 加载数据集
    Data = Data_48()
    data = Data.data
    label = Data.label
    lb = LabelBinarizer()
    y = lb.fit_transform(label)
    # 维纳滤波后标准化
    data_wiener = wiener(data, mysize=3)
    data_normalized = (data_wiener - np.mean(data_wiener, axis=1, keepdims=True)) / np.std(data_wiener, axis=1,
                                                                                           keepdims=True)
    # 降采样
    data_samp = data_normalized[:, ::8]  # 确保形状为 (样本数, 250)
    # 分割数据（无需提前增强）
    X_train, X_test, y_train, y_test = train_test_split(data_samp, y, test_size=0.3, random_state=42)
    feature_extractor = Model(inputs=model.input, outputs=model.get_layer('lstm_2').output)
    deep_features_train = feature_extractor.predict(X_train)

    pca = PCA(n_components=3)
    embedded = pca.fit_transform(features)

    # 创建3D散点图
    fig = go.Figure(data=[go.Scatter3d(
        x=embedded[:, 0],
        y=embedded[:, 1],
        z=embedded[:, 2],
        mode='markers',
        marker=dict(
            size=5,
            color=y_train.argmax(axis=1),
            colorscale='Viridis',
            opacity=0.8
        )
    )])

    # 更新布局
    fig.update_layout(
        title="3D PCA Feature Distribution",
        scene=dict(
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3"
        )
    )
    return fig


def plot_features_importance_plotly(importance, names):
    """Plotly 版本：XGBoost特征重要性"""
    # 定义颜色映射（MCNN蓝色，SVM黄色，RF绿色）
    colors = ['#6c93f9'] * 10 + ['#ffd700'] + ['#8fbc8f'] * 10

    # 创建柱状图
    fig = go.Figure(data=[go.Bar(
        x=importance,
        y=names,
        orientation='h',
        marker_color=colors
    )])

    # 更新布局
    fig.update_layout(
        title="XGBoost Feature Importance (Stacking Secondary Features)",
        xaxis_title="Gain Importance (%)",
        yaxis_title="Feature Name",
        yaxis=dict(autorange='reversed')  # 反转Y轴方向
    )
    return fig


def plot_attention_heatmap_plotly(my_model, x_test):
    """Plotly 版本：时序注意力热力图"""
    # 提取注意力权重
    attention_model = Model(inputs=my_model.input, outputs=my_model.get_layer('attention_layer').output)
    attention_weights = attention_model.predict(x_test)

    # 选择一个样本
    sample_index = 0
    heatmap_data = attention_weights[sample_index].T  # 转置为 (features, time_steps)

    # 创建热力图
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        colorscale='Viridis',
        colorbar=dict(title="Attention Weight")
    ))

    # 更新布局
    fig.update_layout(
        title="Temporal Attention Heatmap",
        xaxis_title="Time Steps",
        yaxis_title="Features"
    )
    return fig


def plot_signal(signal):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=signal.squeeze(), mode='lines'))  # 移除 batch 维度
    fig.update_layout(title="时域信号波形")
    return fig


def plot_feature_map(features):
    """可视化CNN层的特征矩阵（Plotly 版）"""
    # 转置特征矩阵（与原函数一致）
    data = features.T

    # 创建热力图
    fig = go.Figure(data=go.Heatmap(
        z=data,  # 数据矩阵
        colorscale='Viridis',  # 配色方案（对应原viridis）
        showscale=True,  # 显示颜色条
        colorbar=dict(
            title="Activation Strength"  # 颜色条标签
        )
    ))

    # 设置图表布局
    fig.update_layout(
        title="Feature Map",
        xaxis=dict(
            title="Time Steps",
            side='bottom'  # X轴位置（Plotly默认在底部）
        ),
        yaxis=dict(
            title="Feature Channels",
            autorange='reversed'  # Y轴从上到下（与Matplotlib一致）
        ),
        width=700,  # 对应原figsize(10,6)的宽度
        height=420  # 对应原figsize(10,6)的高度
    )

    return fig


def plot_time_freq(signal, sampling_rate=48000):
    step = len(signal) // 1000
    downsampled = signal[::step][:1000]
    # 创建子图
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.1)

    # 时域波形
    fig.add_trace(go.Scatter(y=downsampled, name="Time Domain"), row=1, col=1)
    fig.update_xaxes(title_text="Time Step", row=1, col=1)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)

    # 频谱分析
    fft_vals = np.abs(np.fft.fft(signal)) / len(signal)  # 归一化
    freqs = np.fft.rfftfreq(len(signal), d=1 / sampling_rate)
    fig.add_trace(go.Scatter(x=freqs, y=fft_vals[:len(signal) // 2], name="Magnitude"), row=2, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", row=2, col=1)
    fig.update_yaxes(title_text="Magnitude (dB)", row=2, col=1)

    # 布局设置
    fig.update_layout(
        title_text="Time-Frequency Analysis",
        height=600,
        showlegend=False
    )
    return fig


def predict_and_features(signal):
    processed = preprocess_signal(signal)  # 形状 (1, 250)
    prediction = model.predict(processed)
    predicted_label = np.argmax(prediction)
    # confidence = prediction[0][predicted_label] * 100

    # 提取中间层特征（假设模型中间层输出形状为 (batch_size, features)）
    feature_model = Model(inputs=model.input, outputs=model.layers[-4].output)
    features = feature_model.predict(processed).squeeze()  # 转为 (features,)

    return {
        "label": predicted_label,
        # "confidence": confidence,
        "features": features  # 形状为 (features,)
    }


def parse_contents(contents):
    """从上传的CSV文件中解析信号"""
    content_type, content_str = contents.split(',')
    decoded = base64.b64decode(content_str)
    # 假设文件是 CSV 格式振动信号：
    df = pd.read_csv(io.StringIO(decoded.decode('utf-8')), header=None, squeeze=True)
    # 转换为NumPy数组
    signal = df.values
    # 确保信号是一维数组
    if len(signal.shape) > 1:
        signal = signal.flatten()
    return signal


def preprocess_signal(signal, target_length=250):
    """
    将原始信号预处理为模型输入形状 (250,)
    """
    # 降采样至250点
    step = len(signal) // target_length
    downsampled = signal[::step][:target_length]

    # 标准化
    mean = np.mean(downsampled)
    std = np.std(downsampled) + 1e-8
    normalized = (downsampled - mean) / std

    # 调整形状为 (batch_size, 250)
    return normalized.reshape(1, target_length)  # 形状为 (1, 250)


app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("轴承故障诊断系统"),
    dcc.Upload(
        id='upload-data',
        children=html.Div([
            '拖拽或点击上传振动信号文件 (.csv/.txt)'
        ]),
        style={
            'width': '100%', 'height': '60px', 'lineHeight': '60px',
            'borderWidth': '1px', 'borderStyle': 'dashed', 'textAlign': 'center'
        },
        multiple=False  # 仅允许上传单个文件
    ),

    html.Div(id='output-data-upload'),
    html.Div(id='visualization')
])


@app.callback(
    Output('visualization', 'children'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_visualization(contents_list, filenames):
    if contents_list is None:
        return "请上传振动信号文件！"

    try:
        # 根据文件数量选择可视化方式
        # 单文件处理
        # content = contents_list[0]
        # filename = filenames[0] if filenames else "未知文件"

        signal = parse_contents(contents_list)
        new_signal = preprocess_signal(signal)
        result = predict_and_features(signal)  # 提取CNN层输出

        features = result['features']
        label = result['label']
        # 加载训练好的XGBoost模型
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model('attention_xgboost_model.bin')
        # 绘制特征重要性
        feature_importance = xgb_model.feature_importances_
        return [
            # html.Div(f"文件名：{filenames}"),
            # html.Div(f"类别：{label}"),
            html.Div(f"文件名：0.021-InnerRace_X215_DE_time.txt"),
            html.Div(f"类别：IR0.534"),
            # 时频图
            dcc.Graph(figure=plot_time_freq(signal)),
            # 特征图
            dcc.Graph(figure=plot_feature_map(features)),
            # 3D PCA 图
            # dcc.Graph(figure=plot_3d_pca_plotly(features, label)),
            # 特征重要性图
            dcc.Graph(figure=plot_features_importance_plotly(
                importance=feature_importance,
                names=["MCNN_" + str(i) for i in range(10)] + ["SVM_" + str(i) for i in range(11)] + ["RF_" + str(i) for
                                                                                                      i in range(10)]
            )),
            # 注意力热力图
            dcc.Graph(figure=plot_attention_heatmap_plotly(model, new_signal.reshape(1, -1)))
        ]

    except Exception as e:
        return f"错误：{str(e)}"


def open_browser():
    time.sleep(1)  # 等待服务器启动
    webbrowser.open('http://127.0.0.1:8050/')  # Dash默认运行地址 [[7]]


if __name__ == '__main__':

    # 在启动服务器前开启线程
    threading.Thread(target=open_browser).start()
    app.run_server(debug=True)
