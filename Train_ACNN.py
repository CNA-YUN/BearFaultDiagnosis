import numpy as np
import scipy.signal
from keras.callbacks import EarlyStopping
from keras.metrics import Recall
from keras.optimizers import Adam
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

from evaluate import F1Score
from generate_data import Data_48
from model import ACNN_LSTM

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
# 分割数据（无需提前增强）
X_train, X_test, y_train, y_test = train_test_split(data_samp, y_encoded, test_size=0.3, random_state=42)
# 编译模型
model = ACNN_LSTM()
opt = Adam(learning_rate=0.0006)
model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy', Recall(), F1Score()])
# 训练模型
history = model.fit(X_train, y_train,
                    batch_size=100,
                    epochs=400,
                    validation_data=(X_test, y_test),
                    shuffle=True,
                    callbacks=[EarlyStopping(patience=40, restore_best_weights=True)],
                    verbose=1)  # 显示详细训练过程
# 测试评估
y_pred = model.predict(X_test)
y_true = np.argmax(y_test, axis=1)
y_pred_class = np.argmax(y_pred, axis=1)
print("Classification Report:")
print(classification_report(y_true, y_pred_class, digits=4))
# 保存模型
model.save('ACNN.h5')
