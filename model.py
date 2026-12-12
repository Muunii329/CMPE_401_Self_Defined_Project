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
    def __init__(self, input_dim, cnn_channels=32, lstm_hidden=32, dropout=0.3):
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
            nn.Linear(lstm_hidden * 2, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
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


class CNN1DRegressor(nn.Module):
    def __init__(self, input_dim, cnn_channels=32, dropout=0.3):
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
        self.regressor = nn.Sequential(
            nn.Linear(cnn_channels, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        z = self.conv_block(x.transpose(1, 2)).mean(dim=-1)
        return self.regressor(z), None


class BiLSTMRegressor(nn.Module):
    def __init__(self, input_dim, lstm_hidden=32, dropout=0.3):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.layer_norm = nn.LayerNorm(lstm_hidden * 2)
        self.regressor = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        lstm_out = self.layer_norm(lstm_out)
        pooled = lstm_out.mean(dim=1)
        return self.regressor(pooled), None


class MLPRegressor(nn.Module):
    def __init__(self, input_dim, seq_len=16, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * seq_len, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        flat = x.reshape(x.size(0), -1)
        return self.net(flat), None


def build_model(model_name, input_dim, seq_len=16):
    if model_name == "cnn_bilstm_attn":
        return CNNBiLSTMAttention(input_dim=input_dim)
    if model_name == "bilstm":
        return BiLSTMRegressor(input_dim=input_dim)
    if model_name == "cnn1d":
        return CNN1DRegressor(input_dim=input_dim)
    if model_name == "mlp":
        return MLPRegressor(input_dim=input_dim, seq_len=seq_len)
    raise ValueError(f"Unknown model_name: {model_name}")
