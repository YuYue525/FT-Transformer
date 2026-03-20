import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GEGLU(nn.Module):
    """Gated Linear Unit with GELU activation"""
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


def reglu(x):
    """ReLU-based GLU activation"""
    x, gates = x.chunk(2, dim=-1)
    return x * F.relu(gates)


def geglu(x):
    """GELU-based GLU activation"""
    x, gates = x.chunk(2, dim=-1)
    return x * F.gelu(gates)


class MultiheadAttention(nn.Module):
    def __init__(self, d_token: int, n_heads: int, dropout: float):
        super().__init__()
        if n_heads <= 0 or d_token % n_heads != 0:
            raise ValueError(
                f"n_heads must be positive and divide d_token. "
                f"Got n_heads={n_heads}, d_token={d_token}"
            )
        self.n_heads = n_heads
        self.d_token = d_token
        self.d_k = d_token // n_heads
        
        self.W_q = nn.Linear(d_token, d_token)
        self.W_k = nn.Linear(d_token, d_token)
        self.W_v = nn.Linear(d_token, d_token)
        self.W_out = nn.Linear(d_token, d_token)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # 线性投影 + 分头
        q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # 缩放点积注意力
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 聚合值
        output = torch.matmul(attn_weights, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_token)
        output = self.W_out(output)
        
        return output


class TransformerLayer(nn.Module):
    def __init__(
        self,
        d_token: int,
        n_heads: int,
        d_ffn: int,
        attention_dropout: float,
        ffn_dropout: float,
        residual_dropout: float,
    ):
        super().__init__()
        
        # 多头注意力
        self.attention = MultiheadAttention(d_token, n_heads, attention_dropout)
        self.norm1 = nn.LayerNorm(d_token)
        self.residual_dropout1 = nn.Dropout(residual_dropout)
        
        # 前馈网络 (使用 GEGLU)
        self.linear1 = nn.Linear(d_token, d_ffn * 2)  # *2 for GEGLU
        self.linear2 = nn.Linear(d_ffn, d_token)
        self.norm2 = nn.LayerNorm(d_token)
        self.ffn_dropout = nn.Dropout(ffn_dropout)
        self.residual_dropout2 = nn.Dropout(residual_dropout)

    def forward(self, x):
        # 注意力块
        residual = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.residual_dropout1(x)
        x = x + residual
        
        # FFN 块
        residual = x
        x = self.norm2(x)
        x = self.linear1(x)
        x = geglu(x)  # 使用 GEGLU 激活
        x = self.ffn_dropout(x)
        x = self.linear2(x)
        x = self.residual_dropout2(x)
        x = x + residual
        
        return x


class FeatureTokenizer(nn.Module):
    """
    FT-Transformer 的特征 Tokenizer
    将不同类型的特征转换为统一的 token 表示
    """
    def __init__(
        self,
        num_categorical_features: int,
        num_numerical_features: int,
        num_boolean_features: int,
        cardinalities: list,
        d_token: int,
    ):
        super().__init__()
        
        self.num_categorical = num_categorical_features
        self.num_numerical = num_numerical_features
        self.num_boolean = num_boolean_features
        self.num_features = num_categorical_features + num_numerical_features + num_boolean_features
        
        # 类别特征嵌入
        self.categorical_embeddings = nn.ModuleList()
        for card in cardinalities:
            self.categorical_embeddings.append(nn.Embedding(card, d_token))
        
        # 数值特征嵌入
        self.numerical_embeddings = nn.ModuleList()
        for _ in range(num_numerical_features):
            self.numerical_embeddings.append(nn.Linear(1, d_token))
        
        # 布尔特征嵌入 ('true'->0, 'false'->1, 'null'->2)
        self.boolean_embeddings = nn.ModuleList()
        for _ in range(num_boolean_features):
            self.boolean_embeddings.append(nn.Embedding(3, d_token))
        
        # 特征类型偏置 (每个特征有自己的可学习偏置)
        self.bias = nn.Parameter(torch.Tensor(self.num_features, d_token))
        nn.init.normal_(self.bias, std=0.01)

    def forward(self, categorical_data=None, numerical_data=None, boolean_data=None):
        tokens = []
        
        # 处理类别特征
        for i, emb_layer in enumerate(self.categorical_embeddings):
            if categorical_data is not None and i < categorical_data.size(1):
                token = emb_layer(categorical_data[:, i].long())
                tokens.append(token)
        
        # 处理数值特征
        for i, emb_layer in enumerate(self.numerical_embeddings):
            if numerical_data is not None and i < numerical_data.size(1):
                token = emb_layer(numerical_data[:, i:i+1])
                tokens.append(token)
        
        # 处理布尔特征
        for i, emb_layer in enumerate(self.boolean_embeddings):
            if boolean_data is not None and i < boolean_data.size(1):
                token = emb_layer(boolean_data[:, i].long())
                tokens.append(token)
        
        # 拼接所有 token
        if len(tokens) == 0:
            raise ValueError("No features provided")
        
        x = torch.stack(tokens, dim=1)  # [batch_size, num_features, d_token]
        
        # 添加特征偏置
        x = x + self.bias.unsqueeze(0)
        
        return x


class FTTransformer(nn.Module):
    """
    FT-Transformer: Feature Tokenizer Transformer
    
    基于 "Revisiting Deep Learning Models for Tabular Data" (Gorishniy et al., 2021)
    """
    def __init__(
        self,
        num_categorical_features: int,
        num_numerical_features: int,
        num_boolean_features: int,
        cardinalities: list,
        d_token: int = 32,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ffn_factor: float = 2.0,
        attention_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
        residual_dropout: float = 0.0,
    ):
        super().__init__()
        
        # 特征 Tokenizer
        self.feature_tokenizer = FeatureTokenizer(
            num_categorical_features,
            num_numerical_features,
            num_boolean_features,
            cardinalities,
            d_token,
        )
        
        # Transformer 层
        d_ffn = int(d_token * d_ffn_factor)
        self.layers = nn.ModuleList([
            TransformerLayer(
                d_token,
                n_heads,
                d_ffn,
                attention_dropout,
                ffn_dropout,
                residual_dropout,
            )
            for _ in range(n_layers)
        ])
        
        # 输出层
        self.norm = nn.LayerNorm(d_token)
        
        # 投影头 (用于对比学习)
        self.projection_head = nn.Sequential(
            nn.Linear(d_token, d_token),
            nn.GELU(),
            nn.Linear(d_token, d_token)
        )

    def forward(
        self,
        categorical_data=None,
        numerical_data=None,
        boolean_data=None,
        return_embeddings=False,
    ):
        # 特征 tokenization
        x = self.feature_tokenizer(categorical_data, numerical_data, boolean_data)
        
        # Transformer 编码
        for layer in self.layers:
            x = layer(x)
        
        # 池化：均值池化所有特征 token
        x = x.mean(dim=1)  # [batch_size, d_token]
        x = self.norm(x)
        
        if return_embeddings:
            return x
        
        # 对比学习投影
        z = self.projection_head(x)
        return x, z


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy Loss for contrastive learning"""
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss(reduction="sum")

    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)
        
        # 归一化
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        # 拼接
        z = torch.cat([z_i, z_j], dim=0)
        
        # 相似度矩阵
        sim = torch.matmul(z, z.T) / self.temperature
        
        # 掩码：排除自身
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(mask, -1e9)
        
        # 标签
        labels = torch.arange(batch_size, device=z.device)
        labels = torch.cat([labels + batch_size, labels], dim=0)
        
        loss = self.cross_entropy(sim, labels) / (2 * batch_size)
        return loss
