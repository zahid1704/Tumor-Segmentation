
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import OxfordIIITPet
from  torchvision.transforms import v2
from torchvision import tv_tensors

# Data transformation

train_transforms = v2.Compose([
    v2.Resize(240),
    v2.CenterCrop(240),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomRotation(degrees=15, fill={tv_tensors.Mask: 0}),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# Loading Data
train_dataset = OxfordIIITPetSegmentationDataset(split="trainval", transforms=train_transforms)

# Data loading

train_dataloader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
)