import torch.nn as nn

from .common import ResidualAdd


class EEGProject(nn.Module):
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63):
        super().__init__()

        self.input_dim = eeg_sample_points * channels_num
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, feature_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(feature_dim, feature_dim),
                    nn.Dropout(0.3),
                )
            ),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        return self.model(x)
