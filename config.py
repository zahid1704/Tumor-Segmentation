
# Device Configaration
import torch
def get_device():
  if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
  elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"Using MPS: {torch.backends.mps.device_name()}")
  else:
    device = torch.device("cpu")
    print("Using CPU. WARNING: Computation might be slow")

  return device

device = get_device()