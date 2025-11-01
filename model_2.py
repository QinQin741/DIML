#该网络的特征提取部分的结构是googlenet中全连接层之前的部分网络
from torchvision import models
import torch
from torch import nn
import torch.nn.functional as F
from functions import ReverseLayerF


class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()

        # self.googlenet_model = models.googlenet()  # 使用预训练的GoogLeNet模型
        self.googlenet_model = models.googlenet(weights="IMAGENET1K_V1")  # 使用预训练的GoogLeNet模型
        self.conv1 = self.googlenet_model.conv1
        self.maxpool1 = self.googlenet_model.maxpool1
        self.conv2 = self.googlenet_model.conv2
        self.conv3 = self.googlenet_model.conv3
        self.maxpool2 = self.googlenet_model.maxpool2
        self.inception3a = self.googlenet_model.inception3a
        self.inception3b = self.googlenet_model.inception3b
        self.avgpool = self.googlenet_model.avgpool

        self.class_classifier = nn.Sequential()
        self.class_classifier.add_module('c_fc1', nn.Linear(480, 256))
        self.class_classifier.add_module('c_bn1', nn.BatchNorm1d(256))
        self.class_classifier.add_module('c_relu1', nn.ReLU(True))
        self.class_classifier.add_module('c_drop1', nn.Dropout())
        self.class_classifier.add_module('c_fc2', nn.Linear(256, 128))
        self.class_classifier.add_module('c_bn2', nn.BatchNorm1d(128))
        self.class_classifier.add_module('c_relu2', nn.ReLU(True))
        self.class_classifier.add_module('c_drop2', nn.Dropout())
        self.class_classifier.add_module('c_fc3', nn.Linear(128, 32))
        self.class_classifier.add_module('c_bn3', nn.BatchNorm1d(32))



        self.ISCC_classifier = nn.Sequential()
        self.ISCC_classifier.add_module('m_fc1', nn.Linear(480, 256))
        self.ISCC_classifier.add_module('m_bn1', nn.BatchNorm1d(256))
        self.ISCC_classifier.add_module('m_relu1', nn.ReLU(True))
        self.ISCC_classifier.add_module('m_drop1', nn.Dropout())
        self.ISCC_classifier.add_module('m_fc2', nn.Linear(256, 256))
        self.ISCC_classifier.add_module('m_bn2', nn.BatchNorm1d(256))
        self.ISCC_classifier.add_module('m_relu2', nn.ReLU(True))
        self.ISCC_classifier.add_module('m_drop2', nn.Dropout())
        self.ISCC_classifier.add_module('m_fc3', nn.Linear(256, 128))
        self.ISCC_classifier.add_module('m_bn3', nn.BatchNorm1d(128))
        self.ISCC_classifier.add_module('m_relu3', nn.ReLU(True))
        self.ISCC_classifier.add_module('m_fc4', nn.Linear(128, 2))
        self.ISCC_classifier.add_module('m_softmax', nn.LogSoftmax(dim=1))

        self.IDCI_classifier = nn.Sequential()
        self.IDCI_classifier.add_module('m_fc4', nn.Linear(32, 2))
        self.IDCI_classifier.add_module('m_softmax', nn.LogSoftmax(dim=1))

    def forward(self, input_data, alpha):
        x = self.conv1(input_data)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.avgpool(x)
        feature = torch.flatten(x, 1)
        reverse_feature = ReverseLayerF.apply(feature, alpha)
        domain_output = self.ISCC_classifier(reverse_feature)
        feature_output2 = self.class_classifier(feature)
        class_output= self.IDCI_classifier(feature_output2)

        return class_output, domain_output, feature_output2


class CNNModel1(nn.Module):
    def __init__(self):
        super(CNNModel1, self).__init__()

        # self.googlenet_model = models.googlenet()  # 使用预训练的GoogLeNet模型
        self.googlenet_model = models.googlenet(weights="IMAGENET1K_V1")  # 使用预训练的GoogLeNet模型
        self.conv1 = self.googlenet_model.conv1
        self.maxpool1 = self.googlenet_model.maxpool1
        self.conv2 = self.googlenet_model.conv2
        self.conv3 = self.googlenet_model.conv3
        self.maxpool2 = self.googlenet_model.maxpool2
        self.inception3a = self.googlenet_model.inception3a
        self.inception3b = self.googlenet_model.inception3b
        self.avgpool = self.googlenet_model.avgpool

        self.class_classifier = nn.Sequential()
        self.class_classifier.add_module('c_fc1', nn.Linear(480, 256))
        self.class_classifier.add_module('c_bn1', nn.BatchNorm1d(256))
        self.class_classifier.add_module('c_relu1', nn.ReLU(True))
        self.class_classifier.add_module('c_drop1', nn.Dropout())
        self.class_classifier.add_module('c_fc2', nn.Linear(256, 128))
        self.class_classifier.add_module('c_bn2', nn.BatchNorm1d(128))
        self.class_classifier.add_module('c_relu2', nn.ReLU(True))
        self.class_classifier.add_module('c_drop2', nn.Dropout())
        self.class_classifier.add_module('c_fc3', nn.Linear(128, 32))
        self.class_classifier.add_module('c_bn3', nn.BatchNorm1d(32))



        self.ISCC_classifier = nn.Sequential()
        self.ISCC_classifier.add_module('m_fc1', nn.Linear(480, 256))
        self.ISCC_classifier.add_module('m_bn1', nn.BatchNorm1d(256))
        self.ISCC_classifier.add_module('m_relu1', nn.ReLU(True))
        self.ISCC_classifier.add_module('m_drop1', nn.Dropout())
        self.ISCC_classifier.add_module('m_fc2', nn.Linear(256, 256))
        self.ISCC_classifier.add_module('m_bn2', nn.BatchNorm1d(256))
        self.ISCC_classifier.add_module('m_relu2', nn.ReLU(True))
        self.ISCC_classifier.add_module('m_drop2', nn.Dropout())
        self.ISCC_classifier.add_module('m_fc3', nn.Linear(256, 128))
        self.ISCC_classifier.add_module('m_bn3', nn.BatchNorm1d(128))
        self.ISCC_classifier.add_module('m_relu3', nn.ReLU(True))
        self.ISCC_classifier.add_module('m_fc4', nn.Linear(128, 2))
        self.ISCC_classifier.add_module('m_softmax', nn.LogSoftmax(dim=1))

        self.IDCI_classifier = nn.Sequential()
        self.IDCI_classifier.add_module('m_fc4', nn.Linear(32, 2))
        self.IDCI_classifier.add_module('m_softmax', nn.LogSoftmax(dim=1))

    def forward(self, input_data, alpha):
        x = self.conv1(input_data)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.avgpool(x)
        feature = torch.flatten(x, 1)
        reverse_feature = ReverseLayerF.apply(feature, alpha)
        domain_output = self.ISCC_classifier(reverse_feature)
        feature_output2 = self.class_classifier(feature)
        class_output= self.IDCI_classifier(feature_output2)

        return class_output, domain_output, feature_output2