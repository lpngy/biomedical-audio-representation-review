"""
================================================================================
Classification Models for 3 Technical Routes
================================================================================
Route 1: CNN classifiers for spectrogram-based features
Route 2: SSL feature + classification head
Route 3: Neural Codec Token sequence classifier (NOVEL)
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import torchvision.models as tv_models


# ============================================================
# Route 1: CNN for Spectrogram Inputs
# ============================================================

class CNN2DClassifier(nn.Module):
    """
    2D-CNN classifier for Mel-spectrogram / MFCC / CQT inputs.
    
    Architecture: ConvBlock x4 -> GlobalPool -> FC classifier
    Input: (batch, channels, freq, time)
    Output: (batch, n_classes)
    """
    def __init__(self,
                 input_channels: int = 1,
                 n_classes: int = 2,
                 conv_dims: List[int] = [64, 128, 256, 512],
                 kernel_size: Tuple[int, int] = (3, 3),
                 pool_size: Tuple[int, int] = (2, 2),
                 classifier_dims: List[int] = [512, 256],
                 dropout: float = 0.3,
                 use_se: bool = True):
        super().__init__()
        
        # Build conv blocks
        self.conv_layers = nn.ModuleList()
        in_ch = input_channels
        for out_ch in conv_dims:
            block = self._make_conv_block(in_ch, out_ch, kernel_size, pool_size, dropout, use_se)
            self.conv_layers.append(block)
            in_ch = out_ch
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = self._make_classifier(conv_dims[-1], classifier_dims, n_classes, dropout)
    
    def _make_conv_block(self, in_ch, out_ch, kernel_size, pool_size, dropout, use_se):
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size, padding='same', bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout / 2),
            nn.MaxPool2d(pool_size, ceil_mode=True),
        ]
        if use_se:
            layers.insert(-1, SEBlock(out_ch, reduction=8))
        return nn.Sequential(*layers)
    
    def _make_classifier(self, in_dim, hidden_dims, n_classes, dropout):
        layers = []
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, n_classes))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # x: (batch, channels, freq, time)
        for block in self.conv_layers:
            x = block(x)
        
        # Global average pooling
        x = self.global_pool(x)  # (batch, out_ch, 1, 1)
        x = x.view(x.size(0), -1)  # (batch, out_ch)
        
        # Classifier
        x = self.classifier(x)  # (batch, n_classes)
        return x


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        s = self.squeeze(x).view(b, c)
        s = self.excitation(s).view(b, c, 1, 1)
        return x * s.expand_as(x)


class CNN1DClassifier(nn.Module):
    """
    1D-CNN classifier for raw waveform input.
    
    Architecture: Conv1D x4 -> GlobalPool -> FC classifier
    Input: (batch, 1, samples)
    Output: (batch, n_classes)
    """
    def __init__(self,
                 n_classes: int = 2,
                 conv_dims: List[int] = [64, 128, 256, 512],
                 kernel_sizes: List[int] = [64, 32, 16, 8],
                 strides: List[int] = [2, 2, 2, 2],
                 pool_sizes: List[int] = [4, 4, 4, 2],
                 classifier_dims: List[int] = [512, 256],
                 dropout: float = 0.3):
        super().__init__()
        
        self.conv_layers = nn.ModuleList()
        in_ch = 1
        for out_ch, k, s, p in zip(conv_dims, kernel_sizes, strides, pool_sizes):
            block = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, k, stride=s, padding=k // 2, bias=False),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout1d(dropout / 2),
                nn.MaxPool1d(p),
            )
            self.conv_layers.append(block)
            in_ch = out_ch
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = self._make_classifier(conv_dims[-1], classifier_dims, n_classes, dropout)
    
    def _make_classifier(self, in_dim, hidden_dims, n_classes, dropout):
        layers = []
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, n_classes))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        for block in self.conv_layers:
            x = block(x)
        x = self.global_pool(x).squeeze(-1)
        x = self.classifier(x)
        return x


# ============================================================
# Route 1b: ResNet18 for Spectrogram Inputs (Replace CNN2D)
# ============================================================

class ResNet18Classifier(nn.Module):
    """
    ResNet18 for spectrogram classification.
    
    Replaces the shallow CNN2D with ImageNet-pretrained ResNet18.
    Key modifications:
    - First conv: 3ch→1ch (spectrogram is single channel)
    - Remove final FC layer
    - Add custom classifier head with dropout
    
    Input: (batch, 1, freq, time)
    Output: (batch, n_classes)
    """
    def __init__(self,
                 input_channels: int = 1,
                 n_classes: int = 2,
                 pretrained: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        
        # Load pretrained ResNet18
        try:
            weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = tv_models.resnet18(weights=weights)
        except (AttributeError, TypeError):
            self.backbone = tv_models.resnet18(pretrained=pretrained)
        
        # Modify first conv to accept single channel
        old_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained and input_channels == 1:
            with torch.no_grad():
                self.backbone.conv1.weight = nn.Parameter(
                    old_conv.weight.mean(dim=1, keepdim=True)
                )
        
        # Remove final FC layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


# ============================================================
# Route 2: SSL Feature Classifier Head
# ============================================================

class SSLClassifierHead(nn.Module):
    """
    Classification head on top of SSL features (wav2vec2 / HuBERT).
    
    Supports: mean/max/attention pooling over time dimension
    Input: SSL encoder output (batch, time, hidden_dim) or (batch, hidden_dim)
    Output: (batch, n_classes)
    """
    def __init__(self,
                 input_dim: int = 768,
                 n_classes: int = 2,
                 pool_type: str = "attention",  # "mean", "max", "attention"
                 hidden_dims: List[int] = [768, 256],
                 dropout: float = 0.4):
        super().__init__()
        self.pool_type = pool_type
        
        # Attention pooling
        if pool_type == "attention":
            self.attention = nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.Tanh(),
                nn.Linear(input_dim // 2, 1)
            )
        
        # Classifier
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, n_classes))
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch, time, hidden) or (batch, hidden)
        """
        if x.ndim == 2:
            # Already pooled
            return self.classifier(x)
        
        if self.pool_type == "mean":
            x = x.mean(dim=1)
        elif self.pool_type == "max":
            x = x.max(dim=1)[0]
        elif self.pool_type == "attention":
            attn_weights = self.attention(x).squeeze(-1)  # (batch, time)
            attn_weights = F.softmax(attn_weights, dim=-1)
            x = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden)
        
        return self.classifier(x)


# ============================================================
# Route 3: Neural Codec Token Classifier (KEY NOVELTY)
# ============================================================

class CodecTokenClassifier(nn.Module):
    """
    Discrete Token Sequence Classifier using Transformer.
    
    This is the KEY NOVEL architecture for our paper:
    - Input: EnCodec RVQ token indices (batch, n_quantizers, n_frames)
    - Embedding: Learnable token embeddings per quantizer
    - Encoding: Transformer encoder over token sequence
    - Classification: Pool + MLP classifier
    
    Advantages:
    - Works directly on discrete tokens (no backprop through codec)
    - ~20x smaller than mel-spectrogram
    - Enables LLM-style sequence modeling on audio
    
    Input: (batch, n_quantizers, n_frames) - token indices
    Output: (batch, n_classes)
    """
    def __init__(self,
                 vocab_size: int = 1024,
                 n_quantizers: int = 8,
                 n_classes: int = 2,
                 embedding_dim: int = 256,
                 combine_strategy: str = "sum",  # "sum", "concat", "attention"
                 encoder_layers: int = 2,
                 encoder_heads: int = 4,
                 encoder_dim_feedforward: int = 512,
                 dropout: float = 0.3,
                 max_seq_len: int = 1500,
                 pad_token_id: int = 1024,
                 classifier_dims: List[int] = [256, 128]):
        super().__init__()
        
        self.n_quantizers = n_quantizers
        self.combine_strategy = combine_strategy
        self.pad_token_id = pad_token_id
        
        # Separate embedding table per quantizer (codebook).
        # 额外一个 PAD embedding（索引 vocab_size）用于区分合法 codeword 0。
        self.token_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size + 1, embedding_dim, padding_idx=pad_token_id)
            for _ in range(n_quantizers)
        ])
        
        # Combine embeddings from multiple quantizers
        if combine_strategy == "concat":
            combined_dim = embedding_dim * n_quantizers
            self.combine_proj = nn.Linear(combined_dim, embedding_dim)
        elif combine_strategy == "attention":
            self.combine_proj = nn.MultiheadAttention(
                embedding_dim, encoder_heads, dropout=dropout, batch_first=True
            )
            combined_dim = embedding_dim
        else:  # sum
            combined_dim = embedding_dim
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, embedding_dim) * 0.02
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=combined_dim if combine_strategy != "attention" else embedding_dim,
            nhead=encoder_heads,
            dim_feedforward=encoder_dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=encoder_layers)
        
        # Classification head
        self.norm = nn.LayerNorm(combined_dim if combine_strategy != "attention" else embedding_dim)
        
        layers = []
        in_dim = combined_dim if combine_strategy != "attention" else embedding_dim
        for h_dim in classifier_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, n_classes))
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, token_indices: torch.Tensor):
        """
        Args:
            token_indices: (batch, n_quantizers, n_frames) - integer token indices
        Returns:
            (batch, n_classes) - class logits
        """
        batch_size = token_indices.shape[0]
        n_frames = token_indices.shape[-1]
        
        # Padding mask: PAD token 位置为 True（需被 transformer 忽略）。
        # 所有量化器共享同一帧长，故用第一量化器即可。
        pad_mask = (token_indices[:, 0, :] == self.pad_token_id)  # (batch, n_frames)
        valid_mask = (~pad_mask).float().unsqueeze(-1)  # (batch, n_frames, 1)
        
        # Embed tokens from each quantizer
        embeddings = []
        for q in range(self.n_quantizers):
            emb = self.token_embeddings[q](token_indices[:, q, :])  # (batch, n_frames, emb_dim)
            embeddings.append(emb)
        
        # Combine embeddings
        if self.combine_strategy == "sum":
            x = torch.stack(embeddings, dim=0).sum(dim=0)  # (batch, n_frames, emb_dim)
        elif self.combine_strategy == "concat":
            x = torch.cat(embeddings, dim=-1)  # (batch, n_frames, emb_dim * n_q)
            x = self.combine_proj(x)  # (batch, n_frames, emb_dim)
        elif self.combine_strategy == "attention":
            stacked = torch.stack(embeddings, dim=1)  # (batch, n_q, n_frames, emb_dim)
            x = stacked.mean(dim=1)  # (batch, n_frames, emb_dim)
            attn_out, _ = self.combine_proj(x, x, x)
            x = x + attn_out
        
        # Add positional encoding
        x = x + self.pos_encoding[:, :n_frames, :]
        
        # Transformer encoding (忽略 PAD 位置)
        x = self.transformer(x, src_key_padding_mask=pad_mask)  # (batch, n_frames, dim)
        
        # Masked mean pooling over valid sequence positions
        x = (x * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)  # (batch, dim)
        x = self.norm(x)
        
        # Classifier
        x = self.classifier(x)  # (batch, n_classes)
        return x


# ============================================================
# Unified Lightweight Head (补充实验：消除分类器混杂)
# ============================================================

class UnifiedTransformerHead(nn.Module):
    """共享的小型时序 Transformer 头（作用于帧级特征）。

    各表征先用各自的线性投影映射到公共维度 d_model，
    然后共享同一 Transformer 编码器 + 平均池化 + MLP 分类头，
    从而消除"不同表征配不同分类器"的混杂。
    输入：(batch, n_frames, input_dim)
    """
    def __init__(self, input_dim: int, n_classes: int, d_model: int = 128,
                 n_layers: int = 2, n_heads: int = 4, dim_ff: int = 512,
                 dropout: float = 0.3, max_len: int = 2048):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes))

    def forward(self, x):
        # x: (batch, n_frames, input_dim)
        x = self.proj(x)
        x = x + self.pos[:, :x.size(1), :]
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))
        return self.head(x)


# ============================================================
# Unified Model Factory
# ============================================================

class ModelFactory:
    """Factory for creating classification models matched to representations."""
    
    _registry = {
        'cnn_2d': CNN2DClassifier,
        'cnn_1d': CNN1DClassifier,
        'resnet18': ResNet18Classifier,
        'ssl_head': SSLClassifierHead,
        'codec_token': CodecTokenClassifier,
    }
    
    @classmethod
    def create(cls, name: str, **kwargs):
        if name not in cls._registry:
            raise ValueError(f"Unknown model: {name}. Available: {list(cls._registry.keys())}")
        return cls._registry[name](**kwargs)
    
    @classmethod
    def get_default_model_for_repr(cls, repr_name: str, n_classes: int = 2):
        """Get default model configuration for a representation."""
        defaults = {
            'raw_waveform': ('cnn_1d', {'n_classes': n_classes}),
            'mel_spectrogram': ('cnn_2d', {'n_classes': n_classes, 'input_channels': 1}),
            'mfcc': ('cnn_2d', {'n_classes': n_classes, 'input_channels': 1}),
            'cqt': ('cnn_2d', {'n_classes': n_classes, 'input_channels': 1}),
            'wavelet': ('cnn_2d', {'n_classes': n_classes, 'input_channels': 1}),
            'wav2vec2': ('ssl_head', {'n_classes': n_classes, 'input_dim': 768}),
            'hubert': ('ssl_head', {'n_classes': n_classes, 'input_dim': 768}),
            'encodec_token': ('codec_token', {'n_classes': n_classes}),
        }
        return defaults.get(repr_name, ('cnn_2d', {'n_classes': n_classes}))


if __name__ == "__main__":
    print("=" * 60)
    print("Model Test Suite")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Test CNN2D
    print("\n--- CNN2D Classifier ---")
    model = CNN2DClassifier(input_channels=1, n_classes=4).to(device)
    x = torch.randn(2, 1, 64, 375).to(device)  # mel-spec shape
    out = model(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params / 1e6:.2f}M")
    
    # Test CNN1D
    print("\n--- CNN1D Classifier ---")
    model = CNN1DClassifier(n_classes=2).to(device)
    x = torch.randn(2, 1, 24000).to(device)
    out = model(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params / 1e6:.2f}M")
    
    # Test SSL Head
    print("\n--- SSL Classifier Head ---")
    model = SSLClassifierHead(input_dim=768, n_classes=2).to(device)
    x = torch.randn(2, 100, 768).to(device)  # (batch, time, hidden)
    out = model(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params / 1e6:.2f}M")
    
    # Test Codec Token Classifier (KEY NOVELTY)
    print("\n--- Codec Token Classifier (NOVEL) ---")
    model = CodecTokenClassifier(
        vocab_size=1024,
        n_quantizers=8,
        n_classes=4,
        embedding_dim=256,
        combine_strategy="sum"
    ).to(device)
    x = torch.randint(0, 1024, (2, 8, 1500)).to(device)  # (batch, n_q, frames)
    out = model(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params / 1e6:.2f}M")
    
    # Test factory
    print("\n--- Model Factory ---")
    for repr_name in ['raw_waveform', 'mel_spectrogram', 'wav2vec2', 'encodec_token']:
        model_name, kwargs = ModelFactory.get_default_model_for_repr(repr_name, n_classes=4)
        print(f"  {repr_name:20s} -> {model_name} (n_classes={kwargs['n_classes']})")
    
    print("\n" + "=" * 60)
    print("All model tests passed!")
    print("=" * 60)
