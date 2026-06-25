# -*- coding: utf-8 -*-
"""
Created on Sat Aug 24 23:34:37 2019

@author: Xiaohan Chen
"""

import os
import re

import numpy as np
import scipy.io as scio


class Data_48(object):

    def __init__(self):
        self.data = self.get_data()
        self.label = self.get_label()

    def file_list(self):
        return os.listdir('./MYCWRU/48KDriveEndFault1730/')

    def get_data(self):
        file_list = self.file_list()
        raw_num = 240
        col_num = 2000
        for i in range(len(file_list)):
            file = scio.loadmat('./MYCWRU/48KDriveEndFault1730/{}'.format(file_list[i]))
            for k in file.keys():
                file_matched = re.match('X\d{3}_DE_time', k)
                if file_matched:
                    key = file_matched.group()
            if i == 0:
                data = np.array(file[key][0:480000].reshape(raw_num, col_num))
            else:
                data = np.vstack((data, file[key][0:480000].reshape((raw_num, col_num))))
        return data

    def get_label(self):
        file_list = self.file_list()
        raw_num = 240
        titles = [fname.replace('.mat', '') for fname in file_list]
        labels = []
        for title in titles:
            labels.extend([title] * raw_num)  # 每个文件对应240个样本
        return np.array(labels)


class Data_12(object):

    def __init__(self):
        self.data = self.get_data()
        self.label = self.get_label()

    def file_list(self):
        return os.listdir('./MYCWRU/12KDriveEndFault1730/')

    def get_data(self):
        file_list = self.file_list()
        raw_num = 240
        col_num = 500
        for i in range(len(file_list)):
            file = scio.loadmat('./MYCWRU/12KDriveEndFault1730/{}'.format(file_list[i]))
            for k in file.keys():
                file_matched = re.match('X\d{3}_DE_time', k)
                if file_matched:
                    key = file_matched.group()
            if i == 0:
                data = np.array(file[key][0:120000].reshape(raw_num, col_num))
            else:
                data = np.vstack((data, file[key][0:120000].reshape((raw_num, col_num))))
        return data

    def get_label(self):
        file_list = self.file_list()
        raw_num = 240
        titles = [fname.replace('.mat', '') for fname in file_list]
        labels = []
        for title in titles:
            labels.extend([title] * raw_num)  # 每个文件对应240个样本
        return np.array(labels)
