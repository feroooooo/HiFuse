from .atm import ATMS
from .blur import Brain_Visual_Encoder_EEG, Brain_Visual_Encoder_MEG
from .eeg_project import EEGProject
from .eegnet import EEGNet
from .stae import Shared_Temporal_Attention_Encoder
from .tsconv import TSConv

SUPPORTED_EEG_ENCODERS = (
    "ATM",
    "EEGNet",
    "EEGProject",
    "TSConv",
    "STAE",
    "BVE",
    "BVEMEG",
)


def build_eeg_encoder(
    encoder_type: str,
    *,
    feature_dim: int,
    eeg_sample_points: int,
    channels_num: int,
    subject_ids: list[int] | None = None,
):
    if encoder_type == "ATM":
        if not subject_ids:
            raise ValueError("`ATM` encoder requires non-empty `subject_ids`.")
        return ATMS(
            feature_dim=feature_dim,
            eeg_sample_points=eeg_sample_points,
            channels_num=channels_num,
            subject_ids=subject_ids,
        )
    if encoder_type == "EEGNet":
        return EEGNet(
            feature_dim=feature_dim,
            eeg_sample_points=eeg_sample_points,
            channels_num=channels_num,
        )
    if encoder_type == "EEGProject":
        return EEGProject(
            feature_dim=feature_dim,
            eeg_sample_points=eeg_sample_points,
            channels_num=channels_num,
        )
    if encoder_type == "TSConv":
        return TSConv(
            feature_dim=feature_dim,
            eeg_sample_points=eeg_sample_points,
            channels_num=channels_num,
        )
    if encoder_type == "STAE":
        return Shared_Temporal_Attention_Encoder(
            feature_dim=feature_dim,
            eeg_sample_points=eeg_sample_points,
            channels_num=channels_num,
        )
    if encoder_type == "BVE":
        return Brain_Visual_Encoder_EEG(
            feature_dim=feature_dim,
            channels_num=channels_num,
            eeg_sample_points=eeg_sample_points,
        )
    if encoder_type == "BVEMEG":
        return Brain_Visual_Encoder_MEG(
            feature_dim=feature_dim,
            channels_num=channels_num,
            eeg_sample_points=eeg_sample_points,
        )
    raise ValueError(f"Unsupported EEG encoder type: {encoder_type}")


__all__ = [
    "ATMS",
    "Brain_Visual_Encoder_EEG",
    "Brain_Visual_Encoder_MEG",
    "EEGNet",
    "EEGProject",
    "SUPPORTED_EEG_ENCODERS",
    "Shared_Temporal_Attention_Encoder",
    "TSConv",
    "build_eeg_encoder",
]
