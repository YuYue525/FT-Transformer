# FT-Transformer 快速开始指南 🦐

## 项目概览

这是一个基于 **FT-Transformer (Feature Tokenizer Transformer)** 的表格型数据 embedding 构建方案，专为黑产挖掘设计！

## 快速开始

### 1. 安装依赖

```bash
cd FT-Transformer
pip install -r requirements.txt
```

### 2. 生成示例数据

```bash
python src/generate_sample_data.py --output_path data/sample_data.parquet --n_samples 10000
```

### 3. 训练模型

```bash
python src/train.py --data_path data/sample_data.parquet --config config.yaml --output_dir models
```

### 4. 生成 Embeddings

```bash
python src/inference.py \
  --data_path data/sample_data.parquet \
  --model_path models/ft_transformer_model_best.pth \
  --output_path data/embeddings.parquet
```

### 5. 聚类分析（挖掘黑产）

```bash
python src/cluster_analysis.py \
  --embeddings_path data/embeddings.parquet \
  --original_data_path data/sample_data.parquet \
  --output_dir data \
  --method kmeans \
  --n_clusters 8 \
  --visualize
```

## 项目结构

```
FT-Transformer/
├── src/
│   ├── ft_transformer.py       # FT-Transformer 模型核心实现
│   ├── data_loader.py          # 数据加载和预处理
│   ├── train.py                # 训练脚本
│   ├── inference.py            # 推理脚本（生成embeddings）
│   ├── cluster_analysis.py     # 聚类分析脚本
│   └── generate_sample_data.py # 生成示例数据
├── data/                       # 数据目录
├── models/                     # 模型保存目录
├── config.yaml                 # 配置文件
└── requirements.txt            # 依赖包
```

## FT-Transformer 核心特性

### 1. Feature Tokenizer
- 将每个特征转换为独立的 token
- 支持类别型、数值型、布尔型三种特征
- 每个特征有可学习的偏置项

### 2. Transformer 编码器
- 多头注意力机制
- **GEGLU** 激活函数 (Gated Linear Unit + GELU)
- 残差连接和 Layer Normalization

### 3. 自监督对比学习
- NT-Xent 损失函数
- 支持无标签数据预训练

## 配置说明

在 `config.yaml` 中配置你的特征：

```yaml
model:
  d_token: 32           # Token 维度
  n_layers: 6           # Transformer 层数
  n_heads: 8            # 注意力头数
  d_ffn_factor: 2.0     # FFN 维度因子

features:
  categorical_features:    # 类别型特征 (string)
    - device_model
    - os_version
  numerical_features:      # 数值型特征 (float)
    - boot_time
    - battery_level
  boolean_features:        # 布尔型特征 ('true'/'false'/'null')
    - is_jailbroken
    - has_vpn
```

## FT-Transformer vs SAINT 对比

| 特性 | FT-Transformer | SAINT |
|------|----------------|-------|
| 论文 | Revisiting Deep Learning Models for Tabular Data | SAINT: Improved Neural Networks for Tabular Data |
| 核心架构 | Feature Tokenizer + Transformer | Row Attention + Column Attention |
| 激活函数 | GEGLU | GELU |
| 适用场景 | 分类/回归/自监督 | 自监督对比学习 |
| 实现复杂度 | 中等 | 较高 |

## 黑产挖掘流程

1. **自监督预训练**：使用 FT-Transformer 对大量无标签数据进行对比学习
2. **生成 Embeddings**：用训练好的模型将表格数据转换为高维向量
3. **聚类分析**：通过 K-Means 或 DBSCAN 发现异常聚类
4. **人工审核**：对小聚类进行重点分析，识别黑产样本

## GitHub 仓库

https://github.com/YuYue525/FT-Transformer

## 问题反馈

有问题欢迎提 Issue！🦐
