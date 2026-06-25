import numpy as np
import scipy.signal
from keras.callbacks import EarlyStopping
from keras.metrics import Precision, Recall
from keras.optimizers import Adam
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.svm import SVC
from xgboost import XGBClassifier

from evaluate import F1Score
from generate_data import Data_48
from model import ACNN_LSTM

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
# 分层交叉验证
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
meta_train = np.zeros((X_train.shape[0], 30))  # 10类任务
for fold, (idx_tr, idx_val) in enumerate(skf.split(X_train, y_train.argmax(axis=1))):
    X_tr = X_train[idx_tr]
    X_val = X_train[idx_val]
    y_tr = y_train[idx_tr].argmax(axis=1)
    y_val = y_train[idx_val].argmax(axis=1)
    # 编译深度模型
    model = ACNN_LSTM()
    model.compile(optimizer=Adam(learning_rate=0.0006), loss='categorical_crossentropy',
                  metrics=['accuracy', Precision(), Recall(), F1Score()])
    # 训练深度模型
    model.fit(X_tr, y_train[idx_tr],
              batch_size=100,
              epochs=300,
              validation_data=(X_val, y_train[idx_val]),
              callbacks=[EarlyStopping(patience=30, restore_best_weights=True)],
              verbose=1)
    # 随机森林（RF）
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_tr, y_tr)
    # SVM
    svm = SVC(probability=True, C=1.0, kernel='rbf')
    svm.fit(X_tr, y_tr)
    # 获得各个基模型预测概率
    deep_features_train = model.predict(X_val)
    rf_pred_train = rf.predict_proba(X_val)
    svm_pred_train = svm.predict_proba(X_val)
    # 生成次级特征用于训练
    meta_train[idx_val] = np.hstack([deep_features_train, rf_pred_train, svm_pred_train])

# 使用网格搜索法寻找元模型最佳参数
param_grid = {
    'learning_rate': [0.05, 0.1, 0.15],
    'max_depth': [3, 4, 5],
    'reg_alpha': [0.05, 0.1, 0.2]
}
xgb_search = GridSearchCV(
    XGBClassifier(),
    param_grid,
    cv=3,
    scoring='accuracy'
)
# 使用次级特征训练元模型
xgb_search.fit(meta_train, y_train.argmax(axis=1))
# 保存元模型
best_xgb = xgb_search.best_estimator_
best_xgb.save_model('attention_xgboost_model.bin')
