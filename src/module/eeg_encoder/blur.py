import torch
import torch.nn as nn

class Conv2dWithAbs(nn.Conv2d):

    def __init__(self, *args, doWeightNorm = True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithAbs, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.abs(
                self.weight.data
            )
        return super(Conv2dWithAbs, self).forward(x)

# Blur
class Brain_Visual_Encoder_EEG(nn.Module):
    def __init__(self, feature_dim=1024, channels_num=63, eeg_sample_points=250):

        super(Brain_Visual_Encoder_EEG, self).__init__()

        self.temporal_len   = eeg_sample_points
        self.embed_channels = channels_num
        self.embed_dim      = 200

        self.eeg_encoder = nn.Sequential(
            nn.Linear(self.temporal_len,self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(self.embed_dim,   self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.65),
        )

        self.spatial_conv = Conv2dWithAbs(1,25,kernel_size=(channels_num,1),bias=False)
        self.bn = nn.BatchNorm2d(25)

        self.eeg_adapter = nn.Sequential(
            nn.Linear(25*self.embed_dim,feature_dim),
        )

    def forward(self, x):
        x = self.spatial_conv(x[:,None])
        x = self.bn(x)

        x = self.eeg_encoder(x)
        x = self.eeg_adapter(x.flatten(1))

        return x


class Brain_Visual_Encoder_MEG(nn.Module):
    def __init__(self, feature_dim=1024, channels_num=271, eeg_sample_points=200):
        super(Brain_Visual_Encoder_MEG, self).__init__()

        self.temporal_len = eeg_sample_points
        self.embed_channels = channels_num
        self.embed_dim = 150

        self.eeg_encoder = nn.Sequential(
            nn.Linear(self.temporal_len, self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.65),
        )

        self.spatial_conv = nn.Conv2d(1, 50, kernel_size=(channels_num, 1), bias=False)

        self.eeg_adapter = nn.Sequential(
            nn.Linear(50 * self.embed_dim, feature_dim),
        )

    def forward(self, x):
        x = self.spatial_conv(x[:, None])
        x = self.eeg_encoder(x)
        x = self.eeg_adapter(x.flatten(1))
        return x


if __name__ == "__main__":
    # Example usage
    eeg_sample_points = 250
    channels_num = 17
    feature_dim = 1024
    model = Brain_Visual_Encoder_EEG(feature_dim=feature_dim, channels_num=channels_num, eeg_sample_points=eeg_sample_points)
    # model = Brain_Visual_Encoder_EEG(channels=channels_num, proj_dim=feature_dim, temporal_len=eeg_sample_points)
    
    # Create a dummy EEG input tensor with shape (batch_size, channels_num, eeg_sample_points)
    batch_size = 8
    dummy_eeg_input = torch.randn(batch_size, channels_num, eeg_sample_points)
    
    # Forward pass through the model
    output = model(dummy_eeg_input)
    print(output.shape)  # Expected output shape: (batch_size, feature_dim)
