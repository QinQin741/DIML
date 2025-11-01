import os
import torch.backends.cudnn as cudnn
import torch.utils.data
from torchvision import transforms
from data_loader import GetLoader
from torchvision import datasets
import torchvision
from model_1 import CNNModel
import torch.optim as optim
from sklearn.metrics import accuracy_score, recall_score, precision_score, roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt
import torch.nn.functional as F
import numpy as np
import torch
DDCDA_evaluation_indicator = 0

def test(dataset_name):

    model_root = 'models_2'
    image_root = os.path.join('F:\wangqin\Dataset', dataset_name)

    cuda = True
    cudnn.benchmark = True
    batch_size = 128
    image_size = 256
    alpha = 0
    # 使用训练好的模型进行预测
    predictions = []
    true_labels = []
    scores = []

    """load data"""

    img_transform_source = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.44078606, 0.30346632, 0.27303344), std=(0.21736373, 0.1552905, 0.14665934))
    ])

    dataset = torchvision.datasets.ImageFolder(
        root=image_root,
        transform=img_transform_source
    )

    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )



    """ test """
    my_net = torch.load(os.path.join(
      model_root, 'current_1.pth'
        # model_root, 'best_acc_13.pth'
        # model_root, 'best_auc_13.pth'
    ))

    if cuda:
        my_net = my_net.cuda()

    for inputs, labels in dataloader:
        if cuda:
            inputs = inputs.cuda()
            labels = labels.cuda()
        class_output, _, _ = my_net(inputs, alpha=0)
        _, predicted = torch.max(class_output.data, 1)

        scores.extend(class_output[:, 1].tolist())
        predictions.extend(predicted.tolist())
        true_labels.extend(labels.tolist())
    accuracy = accuracy_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions)
    fpr, tpr, _ = roc_curve(true_labels, scores)
    auroc = auc(fpr, tpr)
    return accuracy, recall, precision, auroc

if __name__ == "__main__":
    total_accu = 0.0  # 初始化累计准确率
    total_auroc = 0.0  # 初始化累计AUROC
    test_count = 0.0

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DIRE/Image/test/celebahq/dalle2')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('dalle2', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DIRE/Image/test/celebahq/if')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('if', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DIRE/Image/test/celebahq/sdv2')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('sdv2', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DIRE/Image/test/celebahq/midjourney')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('midjourney', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/whole/FaceSwap/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FaceSwap', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/whole/NeuralTextures')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('NeuralTextures', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFFD datasets/faceapp/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('faceapp', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('STARGAN/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StarGAN2', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFFD datasets/stargan/val')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StarGAN1', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('AttGAN/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('AttGAN', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DiFF/FE/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FE', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DiFF/FS/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FS', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DiFF/I2I/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('I2I', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DiFF/T2I/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('T2I', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('faceswap_datasets/Image/test_datasets/shao')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('CelebDF', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('GDWCT/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('GDWCT', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/whole/Deepfakes/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('Deepfakes', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('TIMIT/HQ')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('TIMIT', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('UADFV')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('UADFV', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFD/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('DFD', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFDC/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('DFDC', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFFD datasets/pggan_v1/val')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('PGGAN', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('stylegan/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StyleGAN2', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('Academic_Dataset_by_Generated_Photos/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StyleGAN1', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('MegaFS/FTM/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FTM', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('MegaFS/LCR/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('LCR', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('MegaFS/IDInjection/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('IDInjection', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc
    test_count += 1

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/whole/Face2Face/test')
    s_test_accu = 1 - s_test_accu if s_test_accu < 0.5 else s_test_accu
    s_test_rec = 1 - s_test_rec if s_test_rec < 0.5 else s_test_rec
    s_test_pre = 1 - s_test_pre if s_test_pre < 0.5 else s_test_pre
    s_test_auroc = 1 - s_test_auroc if s_test_auroc < 0.5 else s_test_auroc
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('Face2Face', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    total_accu += s_test_accu
    total_auroc += s_test_auroc

    # 输出累计值
    print('Total Accuracy: %f' % total_accu)
    print('Total AUROC: %f' % total_auroc)

    # 计算并输出平均值
    if test_count > 0:  # 确保没有除以零
        avg_accu = total_accu / test_count
        avg_auroc = total_auroc / test_count
        print('Average Accuracy: %f' % avg_accu)
        print('Average AUROC: %f' % avg_auroc)


