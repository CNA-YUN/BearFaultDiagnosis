import numpy as np
import scipy.signal
import xgboost as xgb
from keras.models import load_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.svm import SVC

from evaluate import F1Score
from generate_data import Data_48

# 数据集加载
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
# 加载ACNN模型
model = load_model('ACNN.h5', custom_objects={'F1Score': F1Score})
deep_features_test = model.predict(X_test)
# 随机森林（RF）
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train.argmax(axis=1))
rf_pred_test = rf.predict_proba(X_test)
# SVM
svm = SVC(probability=True, C=1.0, kernel='rbf')
svm.fit(X_train, y_train.argmax(axis=1))
svm_pred_test = svm.predict_proba(X_test)
# 生成次级特征
meta_test = np.hstack([deep_features_test, rf_pred_test, svm_pred_test])
# 加载XGBoost模型
loaded_model = xgb.Booster()
loaded_model.load_model('attention_xgboost_model.bin')
# 预测并计算准确率
dtest = xgb.DMatrix(meta_test)
y_pred_stack = loaded_model.predict(dtest)
print("Stacking Accuracy:", accuracy_score(y_test.argmax(axis=1), y_pred_stack.argmax(axis=1)))
