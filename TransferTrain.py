import numpy as np
import scipy.signal
from keras.callbacks import EarlyStopping
from keras.models import load_model
from keras.optimizers import Adam
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

from evaluate import F1Score
from generate_data import Data_12

# 加载预训练模型
model = load_model('MCNN.h5', custom_objects={'F1Score': F1Score})

# 冻结所有CNN层（Encoder1和Encoder2）
for layer in model.layers:
    if 'ec1' in layer.name or 'ec2' in layer.name:
        layer.trainable = False

# 仅保留LSTM和全连接层可训练
for layer in model.layers:
    if 'lstm' in layer.name or 'output' in layer.name:
        layer.trainable = True

# 验证冻结状态
model.summary()

# 读取数据，生成独热编码标签
Data = Data_12()
data = Data.data
label = Data.label
y_encoded = LabelBinarizer().fit_transform(label)

# 维纳滤波后标准化
data_wiener = scipy.signal.wiener(data, mysize=3)
data_normalized = ((data_wiener - np.mean(data_wiener, axis=1, keepdims=True)) /
                   np.std(data_wiener, axis=1, keepdims=True))
# 降采样
data_samp = data_normalized[:, ::2]  # 确保形状为 (样本数, 250)
# data_samp = data_wiener[:, ::8]

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(data_samp, y_encoded, test_size=0.3, random_state=42)

# 编译模型
model.compile(
    optimizer=Adam(0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy', F1Score()]
)

# 训练模型
history = model.fit(X_train, y_train,
                    batch_size=100,
                    epochs=400,
                    validation_data=(X_test, y_test),
                    shuffle=True,
                    callbacks=[EarlyStopping(patience=40, restore_best_weights=True)],
                    verbose=1)  # 显示详细训练过程

# 预测
predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)
y_true = np.argmax(y_test, axis=1)
print("Classification Report:")
print(classification_report(y_true, predicted_labels, digits=4))
