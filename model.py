import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h):
        scores = self.proj(h)
        weights = F.softmax(scores, dim=1)
        context = torch.sum(h * weights, dim=1)
        return context, weights


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, input_dim, cnn_channels=64, lstm_hidden=64, dropout=0.25):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(input_dim, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
        )

        self.bilstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.layer_norm = nn.LayerNorm(lstm_hidden * 2)
        self.attention = TemporalAttention(lstm_hidden * 2)

        self.regressor = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x_conv = x.transpose(1, 2)
        x_conv = self.conv_block(x_conv)
        x_seq = x_conv.transpose(1, 2)

        lstm_out, _ = self.bilstm(x_seq)
        lstm_out = self.layer_norm(lstm_out)

        context, attn_weights = self.attention(lstm_out)
        out = self.regressor(context)
        return out, attn_weights
