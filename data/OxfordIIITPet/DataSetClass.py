
import numpy as np
import torch
from torchvision.datasets import OxfordIIITPet
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision import tv_tensors

# Dataset Class
class OxfordIIITPetSegmentationDataset(Dataset):
  def __init__(self, split, transforms=None):
    super().__init__()
    if split == "trainval":
      self.dataset_raw = OxfordIIITPet(
      root="./data",
      split="trainval",
      target_types="segmentation",
      download=True,
      )
    else:
      self.dataset_raw = OxfordIIITPet(
      root="./data",
      split="test",
      target_types="segmentation",
      download=True,
      )

    self.transforms = transforms


  def __len__(self):
    return len(self.dataset_raw)

  def __getitem__(self, idx):
    image, mask = self.dataset_raw[idx]

    mask_np = np.array(mask, dtype=np.int64)
    mask_binary = np.where(mask_np == 1, 1, 0)
    mask_tv = tv_tensors.Mask(torch.from_numpy(mask_binary))

    if self.transforms is not None:
      image, mask_tv = self.transforms(image, mask_tv)


    return image, mask_tv.as_subclass(torch.Tensor).long()

