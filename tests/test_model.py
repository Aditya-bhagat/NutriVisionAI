import torch
from models.efficientnet import get_model

model = get_model()

dummy = torch.randn(1, 3, 224, 224)
output = model(dummy)

print(output.shape)