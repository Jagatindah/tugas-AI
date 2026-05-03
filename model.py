"""
model.py - Arsitektur CNN yang Dioptimasi
Fitur: Dropout, Batch Normalization, Transfer Learning support
Dataset: CIFAR-10 (10 kelas)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBlock(nn.Module):
    """Blok CNN dasar dengan Conv2d + BatchNorm + ReLU + Dropout"""
    def __init__(self, in_channels, out_channels, kernel_size=3, 
                 padding=1, dropout_rate=0.3):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 
                               kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout_rate)

    def forward(self, x):
        return self.dropout(self.relu(self.bn(self.conv(x))))


class OptimizedCNN(nn.Module):
    """
    Arsitektur CNN Teroptimasi untuk Klasifikasi Gambar CIFAR-10
    
    Fitur Utama:
    - Batch Normalization pada setiap layer konvolusi
    - Dropout untuk regularisasi (spatial & fully-connected)
    - Skip connections pada beberapa blok
    - Global Average Pooling menggantikan Flatten besar
    """
    
    def __init__(self, num_classes=10, dropout_rate=0.3, base_filters=64):
        super(OptimizedCNN, self).__init__()
        
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # ── Blok 1: Ekstraksi Fitur Awal (32x32 → 16x16) ──────────────────
        self.block1 = nn.Sequential(
            CNNBlock(3, base_filters, dropout_rate=0.1),
            CNNBlock(base_filters, base_filters, dropout_rate=0.1),
            nn.MaxPool2d(2, 2)  # 16x16
        )
        
        # ── Blok 2: Ekstraksi Fitur Menengah (16x16 → 8x8) ────────────────
        self.block2 = nn.Sequential(
            CNNBlock(base_filters, base_filters * 2, dropout_rate=dropout_rate),
            CNNBlock(base_filters * 2, base_filters * 2, dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2)  # 8x8
        )
        
        # ── Blok 3: Ekstraksi Fitur Dalam (8x8 → 4x4) ────────────────────
        self.block3 = nn.Sequential(
            CNNBlock(base_filters * 2, base_filters * 4, dropout_rate=dropout_rate),
            CNNBlock(base_filters * 4, base_filters * 4, dropout_rate=dropout_rate),
            CNNBlock(base_filters * 4, base_filters * 4, dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2)  # 4x4
        )
        
        # ── Global Average Pooling (mengurangi parameter) ──────────────────
        self.gap = nn.AdaptiveAvgPool2d(1)  # → (batch, 256, 1, 1)
        
        # ── Fully Connected Classifier ─────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_filters * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes)
        )
        
        # Weight initialization
        self._initialize_weights()
    
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x
    
    def _initialize_weights(self):
        """Inisialisasi bobot dengan He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ResidualBlock(nn.Module):
    """Residual Block dengan Skip Connection"""
    def __init__(self, channels, dropout_rate=0.3):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout2d(p=dropout_rate)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(self.bn2(self.conv2(out)))
        out += residual  # Skip connection
        return F.relu(out)


class OptimizedCNNResNet(nn.Module):
    """
    Versi CNN dengan Residual Connections (terinspirasi ResNet)
    Digunakan sebagai alternatif jika OptimizedCNN underfitting
    """
    
    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(OptimizedCNNResNet, self).__init__()
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        self.layer1 = nn.Sequential(
            ResidualBlock(64, dropout_rate=0.1),
            nn.MaxPool2d(2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResidualBlock(128, dropout_rate=dropout_rate),
            nn.MaxPool2d(2)
        )
        
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            ResidualBlock(256, dropout_rate=dropout_rate),
            ResidualBlock(256, dropout_rate=dropout_rate),
            nn.MaxPool2d(2)
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.gap(x)
        return self.classifier(x)


# ── Label CIFAR-10 ────────────────────────────────────────────────────────────
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

CIFAR10_CLASSES_ID = {
    'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4,
    'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9
}


def get_model(model_type='optimized', num_classes=10, dropout_rate=0.3, base_filters=64):
    """Factory function untuk membuat model"""
    if model_type == 'optimized':
        return OptimizedCNN(num_classes, dropout_rate, base_filters)
    elif model_type == 'resnet':
        return OptimizedCNNResNet(num_classes, dropout_rate)
    else:
        raise ValueError(f"Model type '{model_type}' tidak dikenal.")


if __name__ == '__main__':
    # Test model
    model = OptimizedCNN()
    dummy_input = torch.randn(4, 3, 32, 32)
    output = model(dummy_input)
    print(f"Model: OptimizedCNN")
    print(f"Input shape : {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameter   : {model.count_parameters():,}")
