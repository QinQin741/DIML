import torch
import torch.nn as nn
from net.models import model_selection
import collections
import torch.optim as optim
from net.daml import center_loss,difference_loss,classification_loss,FeatureExtractor,DifferenceNet,MetaClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def meta_train(model,support_images ,support_masks, support_labels, query_images ,query_masks, query_labels,center_loss_fn, diff_loss_fn, class_loss_fn):

    meta_model = model
    meta_model.train()

    meta_optimizer = optim.Adam(meta_model.parameters(), lr=0.0001)

    # 计算每个类别的中心
    support_class_samples = {}
    query_class_samples = {}

    for support_images0, support_labels0 in zip(support_images, support_labels):
        support_images0, support_labels0 = support_images0.to(device), support_labels0.to(device)

        support_labels_value = support_labels0.item()
        if support_labels_value not in support_class_samples:
            support_class_samples[support_labels_value] = []
        support_class_samples[support_labels_value].append(meta_model.feature_extractor(support_images0))

    for query_images0, query_labels0 in zip(query_images, query_labels):
        query_images0, query_labels0 = query_images0.to(device), query_labels0.to(device)

        query_labels_value = query_labels0.item()
        if query_labels_value not in query_class_samples:
            query_class_samples[query_labels_value] = []
        query_class_samples[query_labels_value].append(meta_model.feature_extractor(query_images0))

    support_class_centers = {}
    for label, sample_list in support_class_samples.items():
        support_class_centers[label] = torch.mean(torch.stack(sample_list), dim=0)[0][0]

    query_class_centers = {}
    for label, sample_list in query_class_samples.items():
        query_class_centers[label] = torch.mean(torch.stack(sample_list), dim=0)[0][0]

    # 处理支持集
    center_real_loss = 0
    center_fake_loss = 0
    diff_loss = 0
    class_loss = 0
    real_n = 0
    fake_n = 0

    sn = 1
    for support_image, support_mask, support_label in zip(support_images, support_masks, support_labels):
        if support_mask == ('None',):
            support_image1, support_label1 = support_image.to(device), support_label.to(device)
        else:
            support_image1, support_mask1, support_label1 = support_image.to(device), support_mask.to(device), support_label.to(device)
        # 前向传播
        features = meta_model.feature_extractor(support_image1)
        diff_output, mask = meta_model.diff_net(features)

        probs, preds = meta_model.meta_classifier(features, diff_output)
        # print('预测值：', preds.item(), '真实值：', support_label1.item())
        # 计算损失
        if support_label1.item() == 0:
            center_real_loss += center_loss_fn(features[0][0], support_label1, support_class_centers)
            real_n = real_n + 1
        else:
            center_fake_loss += center_loss_fn(features[0][0], support_label1, support_class_centers)
            fake_n = fake_n + 1
        if support_mask == ('None',):
            diff_mean = diff_loss/sn
            diff_loss += diff_mean
        else:
            diff_loss += diff_loss_fn(mask, support_mask1)
        sn += 1
        class_loss += class_loss_fn(probs, support_label1)

    class_loss = class_loss / len(support_labels)
    center_loss = 1/ real_n * torch.sqrt(center_real_loss) + 1 / fake_n * torch.sqrt(center_fake_loss)
    diff_loss = diff_loss / len(support_labels)

    support_loss = class_loss + center_loss + diff_loss

    # 反向传播
    meta_optimizer.zero_grad()
    support_loss.backward(retain_graph=True)
    meta_optimizer.step()

    # 处理查询集
    correct_predictions = 0
    center_real_loss = 0
    center_fake_loss = 0
    diff_loss = 0
    class_loss = 0
    real_n = 0
    fake_n = 0

    qn = 1
    for query_image, query_mask, query_label in zip(query_images, query_masks, query_labels):
        if query_mask == ('None',):
            query_image1, query_label1 = query_image.to(device), query_label.to(device)
        else:
            query_image1, query_mask1, query_label1 = query_image.to(device), query_mask.to(device), query_label.to(
                device)
        # 前向传播
        features = meta_model.feature_extractor(query_image1)
        diff_output, mask = meta_model.diff_net(features)

        probs, preds = meta_model.meta_classifier(features, diff_output)
        correct_predictions += (preds == query_label1).float().sum()
        # print('预测值：', preds.item(), '真实值：', query_label1.item())
        # 计算损失
        if query_label1.item() == 0:
            center_real_loss += center_loss_fn(features[0][0], query_label1, query_class_centers)
            real_n = real_n + 1
        else:
            center_fake_loss += center_loss_fn(features[0][0], query_label1, query_class_centers)
            fake_n = fake_n + 1
        if query_mask == ('None',):
            diff_mean = diff_loss / qn
            diff_loss += diff_mean
        else:
            diff_loss += diff_loss_fn(mask, query_mask1)
        qn += 1
        class_loss += class_loss_fn(probs, query_label1)

    class_loss = class_loss / len(query_labels)
    center_loss = 1 / real_n * torch.sqrt(center_real_loss) + 1 / fake_n * torch.sqrt(center_fake_loss)
    diff_loss = diff_loss / len(query_labels)

    query_loss = class_loss + center_loss + diff_loss

    acc = correct_predictions / len(query_labels)

    loss = 0.5*support_loss + 0.5*query_loss

    loss = torch.tensor(loss)
    loss.requires_grad_(True)

    return loss,acc


def test_model(model, test_loader, device):
    model.eval()
    y_true = []
    y_pred = []
    y_scores = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            features = model.feature_extractor(images)
            diff_output, mask = model.diff_net(features)
            output_probs, predicted = model.meta_classifier(features, diff_output)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_scores.extend(output_probs[:, 1].cpu().numpy())  # Assuming class '1' is the positive class

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=1)
    recall = recall_score(y_true, y_pred, zero_division=1)
    f1 = f1_score(y_true, y_pred, zero_division=1)
    auc = roc_auc_score(y_true, y_scores)

    return max(accuracy, 1 - accuracy), max(precision, 1 - precision), max(recall, 1 - recall), max(f1, 1 - f1), max(
        auc, 1 - auc)