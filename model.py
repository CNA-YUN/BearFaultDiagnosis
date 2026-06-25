from keras import Model
from keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dropout, Dense, multiply, Reshape, Flatten, Activation, \
    RepeatVector, Permute, Dot


# 定义注意力层
class AttentionLayer:
    def __call__(self, inputs):
        # 计算注意力权重
        attention = Dense(1, activation='tanh')(inputs)
        attention = Flatten()(attention)
        attention = Activation('softmax')(attention)
        attention = RepeatVector(inputs.shape[-1])(attention)
        attention = Permute([2, 1])(attention)

        # 应用注意力权重
        weighted_input = Dot(axes=1)([inputs, attention])
        return weighted_input


def CNN_LSTM():
    input_seq = Input(shape=(250,))
    X = Reshape((250, 1))(input_seq)

    # Encoder1（低频特征）
    ec1_layer1 = Conv1D(50, 20, strides=2, activation='tanh', padding='valid', name='ec1_conv1')(X)
    ec1_layer2 = Conv1D(30, 10, strides=2, activation='tanh', padding='valid', name='ec1_conv2')(ec1_layer1)
    ec1_outputs = MaxPooling1D(2, name='ec1_pool')(ec1_layer2)

    # Encoder2（高频特征）
    ec2_layer1 = Conv1D(50, 6, strides=1, activation='tanh', padding='valid', name='ec2_conv1')(X)
    ec2_layer2 = Conv1D(40, 6, strides=1, activation='tanh', padding='valid', name='ec2_conv2')(ec2_layer1)
    ec2_layer3 = MaxPooling1D(2, name='ec2_pool1')(ec2_layer2)
    ec2_layer4 = Conv1D(30, 6, strides=1, activation='tanh', padding='valid', name='ec2_conv3')(ec2_layer3)
    ec2_layer5 = Conv1D(30, 6, strides=2, activation='tanh', padding='valid', name='ec2_conv4')(ec2_layer4)
    ec2_outputs = MaxPooling1D(2, name='ec2_pool2')(ec2_layer5)

    # 特征融合
    encoder = multiply([ec1_outputs, ec2_outputs], name='feature_fusion')

    # LSTM 分类器（显式命名层）
    dc_layer1 = LSTM(60, return_sequences=True, name='lstm_1')(encoder)
    dc_layer2 = LSTM(30, name='lstm_2')(dc_layer1)
    dc_layer3 = Dropout(0.5)(dc_layer2)
    dc_layer4 = Dense(10, activation='softmax', name='output')(dc_layer3)

    model = Model(input_seq, dc_layer4)
    return model


def ACNN_LSTM():
    input_seq = Input(shape=(250,))
    X = Reshape((250, 1))(input_seq)

    # Encoder1（低频特征）
    ec1_layer1 = Conv1D(50, 20, strides=2, activation='tanh', padding='valid', name='ec1_conv1')(X)
    ec1_layer2 = Conv1D(30, 10, strides=2, activation='tanh', padding='valid', name='ec1_conv2')(ec1_layer1)
    ec1_outputs = MaxPooling1D(2, name='ec1_pool')(ec1_layer2)

    # Encoder2（高频特征）
    ec2_layer1 = Conv1D(50, 6, strides=1, activation='tanh', padding='valid', name='ec2_conv1')(X)
    ec2_layer2 = Conv1D(40, 6, strides=1, activation='tanh', padding='valid', name='ec2_conv2')(ec2_layer1)
    ec2_layer3 = MaxPooling1D(2, name='ec2_pool1')(ec2_layer2)
    ec2_layer4 = Conv1D(30, 6, strides=1, activation='tanh', padding='valid', name='ec2_conv3')(ec2_layer3)
    ec2_layer5 = Conv1D(30, 6, strides=2, activation='tanh', padding='valid', name='ec2_conv4')(ec2_layer4)
    ec2_outputs = MaxPooling1D(2, name='ec2_pool2')(ec2_layer5)

    # 特征融合
    encoder = multiply([ec1_outputs, ec2_outputs], name='feature_fusion')

    # LSTM 分类器（显式命名层）
    dc_layer1 = LSTM(60, return_sequences=True, name='lstm_1')(encoder)

    # 注意力层
    attention_output = AttentionLayer()(dc_layer1)
    attention_output = Dense(dc_layer1.shape[-1], activation='tanh', name='attention_layer')(attention_output)
    dc_layer2 = LSTM(30, name='lstm_2')(attention_output)
    dc_layer3 = Dropout(0.5)(dc_layer2)
    dc_layer4 = Dense(10, activation='softmax', name='output')(dc_layer3)

    model = Model(input_seq, dc_layer4)
    return model
