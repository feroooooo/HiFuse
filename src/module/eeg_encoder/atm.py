import math
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch import Tensor


class Config:
    def __init__(self, channels_num, seq_len):
        self.task_name = "classification"
        self.seq_len = seq_len
        self.pred_len = seq_len
        self.output_attention = False
        self.d_model = seq_len
        self.embed = "timeF"
        self.freq = "h"
        self.dropout = 0.25
        self.factor = 1
        self.n_heads = 4
        self.e_layers = 1
        self.d_ff = 256
        self.activation = "gelu"
        self.enc_in = channels_num


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()

        weight = torch.zeros(c_in, d_model).float()
        weight.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        weight[:, 0::2] = torch.sin(position * div_term)
        weight[:, 1::2] = torch.cos(position * div_term)

        self.embedding = nn.Embedding(c_in, d_model)
        self.embedding.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return self.embedding(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="fixed", freq="h"):
        super().__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        embed_cls = FixedEmbedding if embed_type == "fixed" else nn.Embedding
        if freq == "t":
            self.minute_embed = embed_cls(minute_size, d_model)
        self.hour_embed = embed_cls(hour_size, d_model)
        self.weekday_embed = embed_cls(weekday_size, d_model)
        self.day_embed = embed_cls(day_size, d_model)
        self.month_embed = embed_cls(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(self, "minute_embed") else 0.0
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])
        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="timeF", freq="h"):
        super().__init__()
        del embed_type
        freq_map = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}
        self.embed = nn.Linear(freq_map[freq], d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class SubjectEmbedding(nn.Module):
    def __init__(self, num_subjects, d_model):
        super().__init__()
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        self.shared_embedding = nn.Parameter(torch.randn(1, d_model))

    def forward(self, subject_ids):
        if subject_ids is None:
            raise ValueError("subject_ids must be provided when subject embeddings are enabled.")

        if not torch.is_tensor(subject_ids):
            subject_ids = torch.as_tensor(subject_ids, device=self.shared_embedding.device)

        subject_ids = subject_ids.to(device=self.subject_embedding.weight.device, dtype=torch.long).view(-1)
        batch_size = subject_ids.size(0)

        subject_emb = self.shared_embedding.expand(batch_size, -1).clone()
        valid_mask = (subject_ids >= 0) & (subject_ids < self.subject_embedding.num_embeddings)
        if valid_mask.any():
            subject_emb[valid_mask] = self.subject_embedding(subject_ids[valid_mask])

        return subject_emb.unsqueeze(1)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type="fixed", freq="h", dropout=0.1, joint_train=False, num_subjects=None):
        super().__init__()
        self.joint_train = joint_train and num_subjects is not None

        if self.joint_train:
            self.value_embedding = nn.ModuleDict({
                str(subject_id): nn.Linear(c_in, d_model) for subject_id in range(num_subjects)
            })
            self.shared_value_embedding = nn.Linear(c_in, d_model)
        else:
            self.value_embedding = nn.Linear(c_in, d_model)
            self.shared_value_embedding = None

        self.position_embedding = PositionalEmbedding(d_model=d_model)
        if embed_type != "timeF":
            self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        else:
            self.temporal_embedding = TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)
        self.subject_embedding = SubjectEmbedding(num_subjects, d_model) if num_subjects is not None else None
        self.mask_token = nn.Parameter(torch.randn(1, d_model))

    def forward(self, x, x_mark, subject_ids=None, mask=None):
        if self.joint_train:
            if subject_ids is None:
                raise ValueError("subject_ids must be provided when joint_train is enabled.")

            subject_ids = subject_ids.view(-1)
            embedded = []
            for index, subject_id in enumerate(subject_ids):
                key = str(int(subject_id.item()))
                if key in self.value_embedding:
                    embedded.append(self.value_embedding[key](x[index]))
                else:
                    embedded.append(self.shared_value_embedding(x[index]))
            x = torch.stack(embedded, dim=0)
        else:
            x = self.value_embedding(x)

        if x_mark is not None:
            x = x + self.temporal_embedding(x_mark) + self.position_embedding(x)

        if mask is not None:
            x = x * (~mask.bool()) + self.mask_token * mask.float()

        if self.subject_embedding is not None:
            subject_emb = self.subject_embedding(subject_ids)
            x = torch.cat([subject_emb, x], dim=1)

        return self.dropout(x)


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        del factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        del tau, delta
        _, _, _, embed_dim = queries.shape
        scale = self.scale or 1.0 / sqrt(embed_dim)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag and attn_mask is not None:
            scores = scores.masked_fill(attn_mask.mask, float("-inf"))

        attention = self.dropout(torch.softmax(scale * scores, dim=-1))
        value = torch.einsum("bhls,bshd->blhd", attention, values)

        if self.output_attention:
            return value.contiguous(), attention
        return value.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        batch_size, query_len, _ = queries.shape
        _, key_len, _ = keys.shape
        num_heads = self.n_heads

        queries = self.query_projection(queries).view(batch_size, query_len, num_heads, -1)
        keys = self.key_projection(keys).view(batch_size, key_len, num_heads, -1)
        values = self.value_projection(values).view(batch_size, key_len, num_heads, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta,
        )
        out = out.view(batch_size, query_len, -1)
        return self.out_projection(out), attn


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=delta)
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class ITransformer(nn.Module):
    def __init__(self, configs, joint_train=False, num_subjects=10):
        super().__init__()
        self.configs = configs
        self.enc_embedding = DataEmbedding(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
            joint_train=joint_train,
            num_subjects=num_subjects,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )

    def forward(self, x_enc, x_mark_enc=None, subject_ids=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        if self.enc_embedding.subject_embedding is not None:
            enc_out = enc_out[:, 1:, :]
        else:
            enc_out = enc_out[:, :self.configs.enc_in, :]
        return enc_out


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40, configs=None):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (configs.enc_in, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e h w -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1)
        x = self.tsconv(x)
        return self.projection(x)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        residual = x
        x = self.fn(x, **kwargs)
        return x + residual


class FlattenHead(nn.Module):
    def forward(self, x):
        return x.contiguous().view(x.size(0), -1)


class EncEeg(nn.Sequential):
    def __init__(self, emb_size=40, configs=None):
        super().__init__(PatchEmbedding(emb_size, configs), FlattenHead())


class ProjEeg(nn.Sequential):
    def __init__(self, embedding_dim, proj_dim=1024, drop_proj=0.5):
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(drop_proj),
                )
            ),
            nn.LayerNorm(proj_dim),
        )


class ATMS(nn.Module):
    def __init__(self, channels_num=63, feature_dim=1024, eeg_sample_points=250, subject_ids=None, num_subjects=10, joint_train=False):
        super().__init__()
        default_config = Config(channels_num, eeg_sample_points)

        self.subject_id_to_index = None
        embedding_subjects_num = num_subjects
        if subject_ids is not None:
            known_subject_ids = list(dict.fromkeys(int(subject_id) for subject_id in subject_ids))
            self.subject_id_to_index = {subject_id: idx for idx, subject_id in enumerate(known_subject_ids)}
            embedding_subjects_num = len(known_subject_ids)

        self.encoder = ITransformer(default_config, joint_train=joint_train, num_subjects=embedding_subjects_num)
        self.enc_eeg = EncEeg(configs=default_config)
        embedding_dim = self._infer_embedding_dim(channels_num, default_config.d_model)
        self.proj_eeg = ProjEeg(embedding_dim=embedding_dim, proj_dim=feature_dim)

    def _infer_embedding_dim(self, channels_num, seq_len):
        was_training = self.enc_eeg.training
        self.enc_eeg.eval()
        with torch.no_grad():
            sample = torch.zeros(1, channels_num, seq_len)
            embedding_dim = self.enc_eeg(sample).shape[-1]
        self.enc_eeg.train(was_training)
        return embedding_dim

    def _map_subject_ids(self, subject_ids):
        if subject_ids is None or self.subject_id_to_index is None:
            return subject_ids

        if not torch.is_tensor(subject_ids):
            subject_ids = torch.as_tensor(subject_ids)

        mapped_subject_ids = torch.full_like(subject_ids, fill_value=-1, dtype=torch.long)
        for raw_subject_id, mapped_subject_id in self.subject_id_to_index.items():
            mapped_subject_ids[subject_ids == raw_subject_id] = mapped_subject_id
        return mapped_subject_ids

    def forward(self, x: Tensor, subject_ids):
        x = x.squeeze(1)
        mapped_subject_ids = self._map_subject_ids(subject_ids)
        x = self.encoder(x, None, mapped_subject_ids)
        eeg_embedding = self.enc_eeg(x)
        return self.proj_eeg(eeg_embedding)
