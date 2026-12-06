from torch import nn
import torch
import numpy as np

class ContrastiveLoss(nn.Module):
    def __init__(self, init_temperature, alpha, beta, learnable: bool, is_softplus: bool):
        super(ContrastiveLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.is_softplus = is_softplus
        
        self.criterion_cls = nn.CrossEntropyLoss()
        self.criterion_mse = nn.MSELoss()
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / init_temperature), requires_grad=learnable)
        self.softplus = nn.Softplus()

    def current_logit_scale(self):
        if self.is_softplus:
            return self.softplus(self.logit_scale)
        return torch.exp(self.logit_scale)

    def compute_image_contrastive_loss(self, eeg_feature, image_feature, return_similarity_matrix=False):
        logit_scale = self.current_logit_scale()
        similarity_matrix_ie = torch.matmul(eeg_feature, image_feature.T) * logit_scale

        labels = torch.arange(eeg_feature.shape[0], device=eeg_feature.device)
        loss_eeg_ie = self.criterion_cls(similarity_matrix_ie, labels)
        loss_img_ie = self.criterion_cls(similarity_matrix_ie.T, labels)
        loss_contrastive_ie = (loss_eeg_ie + loss_img_ie) / 2
        if return_similarity_matrix:
            return loss_contrastive_ie, similarity_matrix_ie
        return loss_contrastive_ie

    def forward(self, eeg_feature, image_feature, text_feature, return_similarity_matrix=False):
        loss_contrastive_ie, similarity_matrix_ie = self.compute_image_contrastive_loss(
            eeg_feature,
            image_feature,
            return_similarity_matrix=True,
        )

        logit_scale = self.current_logit_scale()
        if self.beta != 1.0:
            similarity_matrix_te = torch.matmul(eeg_feature, text_feature.T) * logit_scale

        labels = torch.arange(eeg_feature.shape[0], device=eeg_feature.device)
        if self.beta != 1.0:
            loss_eeg_te = self.criterion_cls(similarity_matrix_te, labels)
            loss_img_te = self.criterion_cls(similarity_matrix_te.T, labels)
            
        if self.alpha != 1.0:
            loss_mse = self.criterion_mse(eeg_feature, image_feature)
        
        # Total loss is the average
        if self.beta != 1.0:
            loss_contrastive_te = (loss_eeg_te + loss_img_te) / 2
            loss_contrastive = self.beta * loss_contrastive_ie + (1 - self.beta) * loss_contrastive_te
        else:
            loss_contrastive = loss_contrastive_ie
        
        if self.alpha != 1.0:
            loss = self.alpha * loss_contrastive + (1 - self.alpha) * loss_mse
        else:
            loss = loss_contrastive
        
        if return_similarity_matrix:
            return loss, similarity_matrix_ie
        return loss
