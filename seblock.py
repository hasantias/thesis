import torch
import torch.nn as nn
import torch.nn.functional as F


# ================= SE Block =================
class SEBlockWithDropout(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channel, channel // reduction, bias=False)
        self.fc2 = nn.Linear(channel // reduction, channel, bias=False)
        self.activation = nn.ReLU(inplace=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc1(y)
        y = self.activation(y)
        y = self.fc2(y)
        y = self.gate(y)
        y = y.view(b, c, 1, 1)
        return x * y


# ================= Feature Extractor =================
class FeatureExtractor(nn.Module):
    def __init__(self, backbone, feature_dim):
        super().__init__()
        self.backbone = backbone
        self.se_block = SEBlockWithDropout(feature_dim)

    def forward(self, x):
        features = self.backbone(x)
        features = features.unsqueeze(-1).unsqueeze(-1)
        features = self.se_block(features)
        features = features.view(features.size(0), -1)
        return features


# ================= Classification Head =================
class ClassificationHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


# ================= Full Model =================
class DermaNetAttentionClient(nn.Module):
    def __init__(self, backbone, feature_dim, num_classes):
        super().__init__()
        self.feature_extractor = FeatureExtractor(backbone, feature_dim)
        self.classifier = ClassificationHead(feature_dim, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits


# ================= Focal Loss =================
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = self.alpha * (1 - pt) ** self.gamma * ce
        return loss.mean()


# ================= Federated Aggregation Stub =================
def federated_average(client_states, client_sizes):
    global_state = {}
    total = sum(client_sizes.values())

    for k in client_states[list(client_states.keys())[0]]:
        agg = 0
        for cid, state in client_states.items():
            weight = client_sizes[cid] / total
            agg = agg + state[k] * weight
        global_state[k] = agg

    return global_state


# ================= Entry =================
def main():
    model = None
    loss_fn = FocalLoss()
    optimizer = None


if __name__ == "__main__":
    main()
    