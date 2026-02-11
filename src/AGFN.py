import math
import torch
import torch.nn as nn
import numpy as np
from scipy.stats import pearsonr
from Template import Template
from utils import *


# ===================== 基础模块定义 =====================
class Residue(nn.Module):
    def __init__(self, input_channels, num_channels, use_1x1conv=False, strides=1):
        super(Residue, self).__init__()
        self.conv1 = nn.Conv1d(input_channels, num_channels, kernel_size=3, padding=1, stride=strides)
        self.conv2 = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=1)
        if use_1x1conv:
            self.conv3 = nn.Conv1d(input_channels, num_channels, kernel_size=1, stride=strides)
        else:
            self.conv3 = None
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(num_channels)
        self.bn2 = nn.BatchNorm1d(num_channels)

    def forward(self, X):
        Y = self.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.conv3(X)
        Y = Y + X
        return self.relu(Y)


def resgp_block(input_channels, num_channels, num_residuals, first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residue(input_channels, num_channels, use_1x1conv=True, strides=2))
        else:
            blk.append(Residue(num_channels, num_channels))
    return blk


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super(ScaledDotProductAttention, self).__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values):
        d = queries.shape[-1]
        scores = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(d)
        self.attention_weight = torch.softmax(scores, dim=-1)
        f = torch.matmul(self.dropout(self.attention_weight), values)
        return f


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, d_k, d_v, h, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        self.h = h
        self.input_dim = input_dim
        self.d_k = d_k
        self.d_v = d_v
        self.fc_q = nn.Linear(input_dim, h * d_k)
        self.fc_k = nn.Linear(input_dim, h * d_k)
        self.fc_v = nn.Linear(input_dim, h * d_v)
        self.fc_o = nn.Linear(h * d_v, input_dim)
        self.dropout = dropout
        self.layer_norm = nn.LayerNorm(input_dim)

    def forward(self, queries, keys, values):
        batch_size, num_queries = queries.shape[:2]
        num_keys = keys.shape[1]

        q = self.fc_q(queries).view(batch_size, num_queries, self.h, self.d_k).permute(0, 2, 1, 3)
        k = self.fc_k(keys).view(batch_size, num_keys, self.h, self.d_k).permute(0, 2, 1, 3)
        v = self.fc_v(values).view(batch_size, num_keys, self.h, self.d_v).permute(0, 2, 1, 3)

        attention = ScaledDotProductAttention(dropout=self.dropout)
        att = attention(q, k, v)
        att = att.permute(0, 2, 1, 3).contiguous().view(batch_size, num_queries, self.h * self.d_v)
        output = self.fc_o(att)
        return self.layer_norm(queries + output)


class MLP(nn.Module):
    def __init__(self, length, hidden_dim, device):
        super().__init__()
        self.device = device
        self.mlp = nn.Sequential(
            nn.Linear(length, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 512)
        )

    def forward(self, x):
        return self.mlp(x)


class Res_Attn(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

        self.b1 = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=21, stride=11, padding=10),  # in_channels=3，正确
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=5, stride=5, padding=2)
        )
        self.b2 = nn.Sequential(*resgp_block(64, 64, 2, first_block=True))  # b1输出64通道，匹配输入
        self.b3 = nn.Sequential(*resgp_block(64, 128, 2))
        self.b4 = nn.Sequential(*resgp_block(128, 256, 2))
        self.b5 = nn.Sequential(*resgp_block(256, 512, 2))
        self.b6 = nn.Sequential(*resgp_block(512, 512, 2))
        self.b7 = nn.Sequential(*resgp_block(512, 512, 2))
        self.resnet = nn.Sequential(self.b1, self.b2, self.b3, self.b4, self.b5, self.b6, self.b7)
        self.mulattn = MultiHeadAttention(512, 512, 512, 8)

    def forward(self, x):

        output = self.resnet(x)

        output = output.transpose(1, 2)
        output = self.mulattn(output, output, output)
        return output



class iADE(nn.Module):
    def __init__(self, length, hidden_dim, device, pedigree_dim=10):
        super().__init__()
        self.device = device
        self.encoder = Res_Attn(device)
        self.decoder = MLP(length, hidden_dim, device)
        self.res_mlp = nn.Sequential(
            nn.Linear(length, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 512)
        )

        self.pedigree_encoder = nn.Sequential(
            nn.Linear(pedigree_dim, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 512)
        )
        self.mulattn = MultiHeadAttention(512, 512, 512, 8)

        self.mlp = nn.Sequential(
            nn.Linear(512 + 512, 256),  # 原特征 + pedigree编码特征
            nn.LeakyReLU(),
            nn.Dropout(0.7),
            nn.Linear(256, 64),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):

        snp = x['snp'].float()  # (batch, snp_len)
        knowledged_snp = x['knowledged_snp'].float()  # 核心修复：已是 (batch, 3, snp_len)，无需transpose
        enc_output = self.encoder(knowledged_snp)  # Res-Attn编码：(batch, seq', 512)


        dec_embedding = self.decoder(snp).unsqueeze(1)  # (batch, 1, 512)
        res = self.res_mlp(snp)  # (batch, 512)


        dec_output = self.mulattn(dec_embedding, enc_output, enc_output).squeeze(1)  # (batch, 512)
        dec_output = dec_output + res  # 残差连接

        pedigree = x['pedigree'].float()  # (batch, 10)
        pedigree_feat = self.pedigree_encoder(pedigree)  # (batch, 512)
        fusion_feat = torch.cat([dec_output, pedigree_feat], dim=1)  # (batch, 1024)


        output = self.mlp(fusion_feat)  # (batch, 1)
        return output



class AGFN(Template):
    def __init__(self, cfg, build=True):
        super().__init__(cfg)
        snp_length = cfg['length']
        self.device = self.device  # 继承自Template的device
        # 初始化核心模型
        self.model = iADE(snp_length, 1024, self.device)

        if build:
            self.build()

    def build(self):
        # 模型移到指定设备
        self.to(self.device)


    def get_data_dict_from_dataloader(self, data):
        snp = data['snp'].to(self.device)  # (batch, snp_len) 例如 (2, 75780)
        gwas = data['gwas'].to(self.device).float()  # (batch,) 例如 (2,)
        lit = data['lit'].to(self.device).float()  # (batch,) 例如 (2,)
        phen = data['phen'].reshape(-1, 1).to(self.device)  # (batch, 1)
        pedigree = data['pedigree'].to(self.device)  # (batch, 10)


        batch_size, snp_len = snp.shape

        gwas_expand = gwas.unsqueeze(1).repeat(1, snp_len)  # (batch, snp_len)
        lit_expand = lit.unsqueeze(1).repeat(1, snp_len)  # (batch, snp_len)

        knowledged_snp = torch.stack([
            snp.float(),
            gwas_expand,
            lit_expand
        ], dim=1)


        inputs = {
            'snp': snp,
            'knowledged_snp': knowledged_snp,
            'pedigree': pedigree
        }
        labels = {'phen': phen}

        return {'inputs': inputs, 'labels': labels}


    def loss(self, outputs, data_dict):
        y = data_dict['labels']['phen']  # (batch, 1)
        y_hat = outputs['phen_pred']  # (batch, 1)
        loss = nn.MSELoss()(y, y_hat)
        loss_details = {'mse_loss': loss.item()}
        return loss, loss_details


    def analyse_predictions(self, y_true, y_pred, info={}):

        y_true = y_true['phen'].squeeze().cpu().detach().numpy()
        y_pred = y_pred['phen_pred'].squeeze().cpu().detach().numpy()
        assert y_true.shape == y_pred.shape, f'y_true: {y_true.shape}, y_pred: {y_pred.shape}'

        metrics_all = {}
        epoch_loss = info['epoch_loss']
        phase = info['phase']
        metrics_all[f'{phase}_epoch_loss'] = epoch_loss


        mse = np.mean((y_pred - y_true) ** 2)
        mae = np.mean(np.abs(y_pred - y_true))

        try:
            pcc = pearsonr(y_pred, y_true)[0]
        except:
            pcc = 0.0

        metrics_all['mse'] = mse
        metrics_all['pcc'] = pcc
        metrics_all['mae'] = mae
        return metrics_all


    def forward(self, x):
        outputs = {}
        outputs['phen_pred'] = self.model(x)  # 匹配loss方法的键
        return outputs