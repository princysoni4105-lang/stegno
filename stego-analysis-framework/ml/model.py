"""Deep Learning architecture for binary steganalysis and technique classification.
Incorporates:
1. Spatial Rich Model (SRM) multi-kernel high-pass spatial filter bank
2. Truncated Linear Units (TLU) to suppress large image edge outliers
3. Average pooling to preserve noise residual statistics
4. Dual-head output for binary (cover vs. stego) and multi-technique classification
"""
from typing import Tuple
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    nn = object


if HAS_TORCH:
    class SRMFilterBank(nn.Module):
        """
        Fixed SRM high-pass spatial filter bank.
        Applies:
        - 1st-order differences [-1, 1]
        - 2nd-order differences [-1, 2, -1]
        - 3x3 Laplacian [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
        - 5x5 KV filter (high-order edge residual)
        """
        def __init__(self):
            super().__init__()
            laplacian = torch.tensor([
                [0.0,  1.0, 0.0],
                [1.0, -4.0, 1.0],
                [0.0,  1.0, 0.0]
            ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            diff2 = torch.tensor([
                [0.0,  0.0, 0.0],
                [-1.0, 2.0, -1.0],
                [0.0,  0.0, 0.0]
            ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            kv_5x5 = torch.tensor([
                [-1.0,  2.0,  -2.0,  2.0, -1.0],
                [ 2.0, -6.0,   8.0, -6.0,  2.0],
                [-2.0,  8.0, -12.0,  8.0, -2.0],
                [ 2.0, -6.0,   8.0, -6.0,  2.0],
                [-1.0,  2.0,  -2.0,  2.0, -1.0]
            ], dtype=torch.float32) / 12.0

            self.register_buffer("laplacian", laplacian.repeat(3, 1, 1, 1))
            self.register_buffer("diff2", diff2.repeat(3, 1, 1, 1))
            self.register_buffer("kv", kv_5x5.unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            res_lap = F.conv2d(x, self.laplacian, padding=1, groups=3)
            res_diff = F.conv2d(x, self.diff2, padding=1, groups=3)
            res_kv = F.conv2d(x, self.kv, padding=2, groups=3)
            residuals = torch.cat([res_lap, res_diff, res_kv], dim=1)
            return torch.clamp(residuals, -3.0, 3.0)


    class StegoNet(nn.Module):
        """
        Steganalysis-aware CNN architecture inspired by Xu-Net and SRNet.
        Uses un-interpolated inputs, SRM filter bank, TLU activations, and average pooling.
        """
        def __init__(self, num_techniques: int = 5):
            super().__init__()
            self.srm_bank = SRMFilterBank()

            self.conv1 = nn.Conv2d(12, 32, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)

            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(64)
            self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
            self.bn3 = nn.BatchNorm2d(128)
            self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

            self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)
            self.bn4 = nn.BatchNorm2d(256)
            self.pool3 = nn.AvgPool2d(kernel_size=2, stride=2)

            self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)
            self.bn5 = nn.BatchNorm2d(256)
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

            self.dropout = nn.Dropout(p=0.4)

            self.fc_binary = nn.Sequential(
                nn.Linear(256, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(64, 2)
            )

            self.fc_technique = nn.Sequential(
                nn.Linear(256, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(64, num_techniques)
            )

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            residuals = self.srm_bank(x)
            combined = torch.cat([x, residuals], dim=1)

            x1 = F.relu(self.bn1(self.conv1(combined)))
            x2 = self.pool1(F.relu(self.bn2(self.conv2(x1))))
            x3 = self.pool2(F.relu(self.bn3(self.conv3(x2))))
            x4 = self.pool3(F.relu(self.bn4(self.conv4(x3))))
            x5 = self.global_pool(F.relu(self.bn5(self.conv5(x4))))

            feat = torch.flatten(x5, 1)
            feat = self.dropout(feat)

            binary_logits = self.fc_binary(feat)
            technique_logits = self.fc_technique(feat)

            return binary_logits, technique_logits
else:
    class StegoNet:
        def __init__(self, *args, **kwargs):
            pass
