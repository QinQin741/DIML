import torch
import random


cuda = True
def resize_matrix(A, B):
    """
    将两个矩阵A和B的0维（行数）调整为相同大小。
    如果一个矩阵的0维大于另一个，则减小它的0维大小以匹配较小的矩阵。

    参数:
    A (torch.Tensor): 第一个矩阵
    B (torch.Tensor): 第二个矩阵

    返回:
    torch.Tensor, torch.Tensor: 调整后的两个矩阵
    """
    # 比较A和B在0维上的大小，并将大矩阵减小到与小矩阵相同的0维大小
    if A.size(0) > B.size(0):
        # 如果A的行数大于B，则调整A的行数与B相同
        A = A.narrow(0, 0, B.size(0))
    elif A.size(0) < B.size(0):
        # 如果A的行数小于B，则调整B的行数与A相同
        B = B.narrow(0, 0, A.size(0))

    return A, B
def meta_train(maml, support_images_1, support_labels_1, support_domain_label_1, support_images_2, support_labels_2, support_domain_label_2, q_images, q_labels, alpha, loss_class, loss_domain,  MMD, optimizer):
    my_net = maml.clone()

    s_class_output1, s_domain_output1, s_feature_output1 = my_net(support_images_1, alpha=alpha)

    zero_s1_IDCI = torch.where(support_labels_1 == 0)[0]
    zero_selected_s1_IDCI = s_feature_output1[zero_s1_IDCI, :]
    one_s1_IDCI = torch.where(support_labels_1 == 1)[0]
    one_selected_s1_IDCI = s_feature_output1[one_s1_IDCI, :]

    err_s1_label = loss_class(s_class_output1, support_labels_1)
    err_s1_domain = loss_domain(s_domain_output1, support_domain_label_1)

    s_class_output2, s_domain_output2, s_feature_output2 = my_net(support_images_2, alpha=alpha)

    zero_s2_IDCI = torch.where(support_labels_2 == 0)[0]
    zero_selected_s2_IDCI = s_feature_output2[zero_s2_IDCI, :]
    one_s2_IDCI = torch.where(support_labels_2 == 1)[0]
    one_selected_s2_IDCI = s_feature_output2[one_s2_IDCI, :]

    err_s2_label = loss_class(s_class_output2, support_labels_2)
    err_s2_domain = loss_domain(s_domain_output2, support_domain_label_2)

    # 计算Average class discrepancy损失

    zero_selected_s1_IDCI, one_selected_s1_IDCI = resize_matrix(zero_selected_s1_IDCI, one_selected_s1_IDCI)
    err_1_IDCI = MMD(source=zero_selected_s1_IDCI, target=one_selected_s1_IDCI)
    zero_selected_s2_IDCI, one_selected_s2_IDCI = resize_matrix(zero_selected_s2_IDCI, one_selected_s2_IDCI)
    err_2_IDCI = MMD(source=zero_selected_s2_IDCI, target=one_selected_s2_IDCI)

    err_IDCI = err_1_IDCI + err_2_IDCI

    ##将两组损失相加得到总损失，并进行反向传播更新权重θ'

    loss_total_support_sets =0.4 * (err_s1_label + err_s2_label) + 0.5 * (err_s1_domain + err_s2_domain) - 0.1 * err_IDCI
    return loss_total_support_sets