import numpy as np
import torch
import torch.nn as nn

from .common import ResidualAdd


class Shared_Temporal_Attention_Encoder(nn.Module):
    def __init__(
        self,
        feature_dim=1024,
        eeg_sample_points=250,
        channels_num=63,
        drop_proj=0.3,
    ):
        super().__init__()

        self.channels_num = channels_num
        self.input_dim = self.channels_num * eeg_sample_points
        self.eeg_sample_points = eeg_sample_points
        self.temporal_attention = nn.Parameter(torch.ones(eeg_sample_points))

        self.model = nn.Sequential(
            nn.Linear(self.input_dim, feature_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(feature_dim, feature_dim),
                    nn.Dropout(drop_proj),
                )
            ),
            nn.LayerNorm(feature_dim),
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x):
        batch_size = x.shape[0]
        x_reshaped = x.view(batch_size, self.channels_num, self.eeg_sample_points)

        temporal_weights = torch.softmax(self.temporal_attention, dim=0)
        x_weighted = x_reshaped * temporal_weights.unsqueeze(0).unsqueeze(0)
        x_flat = x_weighted.view(batch_size, self.input_dim)

        return self.model(x_flat)
