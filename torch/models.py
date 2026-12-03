"""CNN and frozen-backbone ResNet18 models from the original experiments."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class Cifar10CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(16 * 8 * 8, 10))

    def forward(self, images):
        return self.classifier(self.features(images))


class Cifar10Transfer(nn.Module):
    def __init__(self, weights=ResNet18_Weights.IMAGENET1K_V1):
        super().__init__()
        self.backbone = resnet18(weights=weights, progress=True)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 10)

    def extract_features(self, images):
        value = self.backbone.conv1(images)
        value = self.backbone.bn1(value)
        value = self.backbone.relu(value)
        value = self.backbone.maxpool(value)
        value = self.backbone.layer1(value)
        value = self.backbone.layer2(value)
        value = self.backbone.layer3(value)
        value = self.backbone.layer4(value)
        value = self.backbone.avgpool(value)
        return torch.flatten(value, 1)

    def classify_features(self, features):
        return self.backbone.fc(features)

    def forward(self, images):
        return self.classify_features(self.extract_features(images))
