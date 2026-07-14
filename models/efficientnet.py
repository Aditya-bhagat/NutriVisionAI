import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

from models.config import NUM_CLASSES


class FoodClassifier(nn.Module):
    """
    EfficientNet V2-S model for food classification.
    """

    def __init__(self):
        super().__init__()

        # Load pretrained EfficientNet V2-S
        self.model = efficientnet_v2_s(
            weights=EfficientNet_V2_S_Weights.DEFAULT
        )

        # Number of input features to the classifier
        in_features = self.model.classifier[1].in_features

        # Replace classifier for our dataset
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, NUM_CLASSES)
        )

    def forward(self, x):
        return self.model(x)


def get_model():
    """
    Returns the initialized model.
    """
    return FoodClassifier()