from torchvision.datasets import Food101

print("Downloading Food-101 Training Set...")
Food101(
    root="../dataset",
    split="train",
    download=True
)

print("Downloading Food-101 Test Set...")
Food101(
    root="../dataset",
    split="test",
    download=True
)

print("\nDownload Complete!")