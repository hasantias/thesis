import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b3


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        pass


class DermaNetAttention(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.backbone = efficientnet_b3(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        # transformation needed
        self.se_block = SEBlock(in_features)

        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        pass


class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        pass


def main():
    model = DermaNetAttention(num_classes=0)
    criterion = FocalLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)


if __name__ == "__main__":
    main()