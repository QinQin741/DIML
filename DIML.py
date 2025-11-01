import random
import os
import sys
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import collections
import numpy as np
from data_loader import GetLoader
from torchvision import datasets
from torchvision import transforms
from model_2 import CNNModel,CNNModel1
from test_classifier import test
from meta_learn import meta_train
import torchvision
import torch
import torch.nn as nn
import learn2learn as l2l




model_root = 'models_2'
cuda = True
start_lr = 1e-4
fast_lr = 1e-4
image_size = 256
best_accu_t = 0
best_AUC_t = 0
num_epochs = 2000  # 训练的总轮数
batch_size = 8  # 每个epoch中的batch数量
support_size = 8  # 支持集中的样本数量
query_size = 8  # 查询集中的样本数量

manual_seed = 0
random.seed(manual_seed)
torch.manual_seed(manual_seed)

# 定义数据集路径列表
source_dataset_name1 = 'Total_datasets'
dataset_roots = [
    'F:/wangqin/Dataset/stylegan/train',
    'F:/wangqin/Dataset/STARGAN/train',
    'F:/wangqin/Dataset/sourece_Datasets/train2/CelebDF',
    'F:/wangqin/Dataset/sourece_Datasets/train2/Deepfakes',
    'F:/wangqin/Dataset/sourece_Datasets/train2/GDWCT',
    'F:/wangqin/Dataset/AttGAN/train',
    # 继续添加其他数据集路径...
]
# 数据预处理和加载函数
def load_data(root):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.44090933, 0.30313978, 0.27302197), std=(0.21757561, 0.15543477, 0.14678976))
    ])
    dataset = datasets.ImageFolder(root=root, transform=transform)
    return dataset
class MMDLoss(nn.Module):
    '''
    计算源域数据和目标域数据的MMD距离
    Params:
    source: 源域数据（n * len(x))
    target: 目标域数据（m * len(y))
    kernel_mul:
    kernel_num: 取不同高斯核的数量
    fix_sigma: 不同高斯核的sigma值
    Return:
    loss: MMD loss
    '''
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5, fix_sigma=None, **kwargs):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        self.kernel_type = kernel_type

    def guassian_kernel(self, source, target, kernel_mul, kernel_num, fix_sigma):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i)
                          for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp)
                      for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def linear_mmd2(self, f_of_X, f_of_Y):
        loss = 0.0
        delta = f_of_X.float().mean(0) - f_of_Y.float().mean(0)
        loss = delta.dot(delta.T)
        return loss

    def forward(self, source, target):
        if self.kernel_type == 'linear':
            return self.linear_mmd2(source, target)
        elif self.kernel_type == 'rbf':
            batch_size = int(source.size()[0])
            kernels = self.guassian_kernel(
                source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
            XX = torch.mean(kernels[:batch_size, :batch_size])
            YY = torch.mean(kernels[batch_size:, batch_size:])
            XY = torch.mean(kernels[:batch_size, batch_size:])
            YX = torch.mean(kernels[batch_size:, :batch_size])
            loss = torch.mean(XX + YY - XY - YX)
            return loss
# load model
my_net = CNNModel()
my_net1 = CNNModel1()
Resume = False
# Resume = True
if Resume:
    my_net = torch.load(os.path.join(
        model_root, 'current_11.pth'
    ))

model_initial_state_dict = CNNModel1().state_dict()
my_net.load_state_dict(model_initial_state_dict, strict=False)

maml = l2l.algorithms.MAML(my_net, lr=fast_lr, allow_unused=True)
loss_class = torch.nn.NLLLoss()
loss_domain = torch.nn.NLLLoss()
MMD = MMDLoss()
if cuda:
    loss_class = loss_class.cuda()
    loss_domain = loss_domain.cuda()
    MMD = MMD.cuda()
    maml = maml.cuda()

optimizer = optim.Adam(maml.parameters(), lr=start_lr)




# training
if __name__ == "__main__":
    # 开始训练过程
    for epoch in range(num_epochs):
        for batch in range(batch_size):

            p = float(batch + epoch * batch_size) / num_epochs / batch_size
            alpha = 2. / (1. + np.exp(-10 * p)) - 1



            support_datasets_indices = random.sample(range(len(dataset_roots)), 2)

            support_images_1, support_labels_1 = [], []
            support_images_2, support_labels_2 = [], []

            for idx in support_datasets_indices:
                support_dataset = load_data(dataset_roots[idx])  #
                support_loader = torch.utils.data.DataLoader(support_dataset,
                                                             batch_size=support_size,
                                                             shuffle=True)  # 加载支持集数据并创建DataLoader对象

                if idx == support_datasets_indices[0]:
                    images, labels = next(iter(support_loader))
                    if cuda:
                        images = images.cuda()
                        labels = labels.cuda()

                    support_images_1.append(images)
                    support_labels_1.append(labels)
                    if len(support_images_1) >= support_size:
                            break

                    support_images_1 = torch.cat(support_images_1)[:support_size]
                    support_labels_1 = torch.cat(support_labels_1)[:support_size]
                    support_domain_label_1 = torch.zeros(support_size).long()
                    if cuda:
                        support_domain_label_1=support_domain_label_1.cuda()


                else:
                    images, labels = next(iter(support_loader))
                    s= len(support_loader)
                    if cuda:
                        images = images.cuda()
                        labels = labels.cuda()
                    support_images_2.append(images)
                    support_labels_2.append(labels)
                    if len(support_images_2) >= support_size:
                        break

                    support_images_2 = torch.cat(support_images_2)[:support_size]
                    support_labels_2 = torch.cat(support_labels_2)[:support_size]
                    support_domain_label_2 = torch.ones(support_size).long()
                    if cuda:
                        support_domain_label_2 = support_domain_label_2.cuda()


            query_dataset_index = random.choice(
                [i for i in range(len(dataset_roots)) if i not in support_datasets_indices])  # 随机选择一个不在支持集中剩余的数据集作为查询集

            query_dataset_loader = torch.utils.data.DataLoader(load_data(dataset_roots[query_dataset_index]),
                                                               batch_size=query_size,
                                                               shuffle=True)  # 加载查询集数据并创建DataLoader对象

            images, labels = next(iter(query_dataset_loader))

            if cuda:
                images = images.cuda()
                labels = labels.cuda()
            q_images = images
            q_labels = labels

            loss_query = meta_train(maml, support_images_1, support_labels_1, support_domain_label_1, support_images_2,
                              support_labels_2, support_domain_label_2, q_images, q_labels, alpha, loss_class, loss_domain, MMD, optimizer)
            optimizer.zero_grad()
            loss_query.backward(retain_graph=True)
            optimizer.step()

            sys.stdout.write('\r epoch: %d, [iter: %d / all %d],  Q_err1: %f'\
                  % (epoch, batch + 1, batch_size, loss_query.item()))
            sys.stdout.flush()

        print('\n')
        print('epoch: %d, [iter: %d / all %d], err1: %f\n'% (epoch, batch + 1, batch_size, loss_query.item()))


        torch.save(maml, '{0}/current_1.pth'.format(model_root))



        if epoch % 10 == 0:
            with torch.no_grad():
                accu_t, _, _, AUC_t = test(source_dataset_name1)
            print('Accuracy of the %s dataset: %f\n' % ('target', accu_t))
            print('AUC of the %s dataset: %f\n' % ('target', AUC_t))
            if accu_t > best_accu_t:
                best_accu_t = accu_t
                torch.save(maml, '{0}/best_acc_1.pth'.format(model_root))
            if AUC_t > best_AUC_t:
                best_AUC_t = AUC_t
                torch.save(maml, '{0}/best_auc_1.pth'.format(model_root))
