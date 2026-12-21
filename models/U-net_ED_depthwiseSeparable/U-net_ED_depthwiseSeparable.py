
# Baseline U-net architecture
import torch
import torch.nn as nn
import torch.nn.functional as F

# depthwise separable Convolution
def depthwise_separable_conv(in_channels, out_channels):
  return [nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
              nn.BatchNorm2d(in_channels),
              nn.ReLU(),
              nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
              nn.BatchNorm2d(out_channels),
              nn.ReLU(),]

# 1. Double Convolution Block
class DoubleConV(nn.Module):
  def __init__(self, in_channels, out_channels, dropout_p=0.0):
    super().__init__()

    layers =[
              *depthwise_separable_conv(in_channels, out_channels),
              *depthwise_separable_conv(out_channels, out_channels)
    ]

    if dropout_p > 0.0:
      layers.append(nn.Dropout2d(p=dropout_p))


    self.conV = nn.Sequential(*layers)

  def forward(self, x):
    return self.conV(x)


#Convolution for bottleneck

class BottleneckConV(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.btneck = nn.Sequential(
              nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
              nn.BatchNorm2d(out_channels),
              nn.ReLU(),
              nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
              nn.BatchNorm2d(out_channels),
              nn.ReLU()
    )

  def forward(self, x):
      return self.btneck(x)



# 2. U-Net Architecture

class U_Net(nn.Module):

  def __init__(self, in_channels=3, num_classes=2):
    super().__init__()
    # Encoder
    self.encoder_block1 = DoubleConV(in_channels, 64)
    self.encoder_block2 = DoubleConV(64, 128)
    self.encoder_block3 = DoubleConV(128, 256)
    self.encoder_block4 = DoubleConV(256, 512)

    # BottleNeck

    self.bottleneck = BottleneckConV(512, 1024)

    # Decoder
    self.up_sample4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
    self.decoder_block4 = DoubleConV(1024, 512)
    self.up_sample3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
    self.decoder_block3 = DoubleConV(512, 256)
    self.up_sample2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
    self.decoder_block2 = DoubleConV(256, 128)
    self.up_sample1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
    self.decoder_block1 = DoubleConV(128, 64)


    #final output layer
    self.final_layer = nn.Conv2d(64, num_classes, kernel_size=1)


  # Forward Propagation

  def forward(self, x):
      # Encoder
    en1 = self.encoder_block1(x)
    en2 = self.encoder_block2(F.max_pool2d(en1, kernel_size=2, stride=2))
    en3 = self.encoder_block3(F.max_pool2d(en2, kernel_size=2, stride=2))
    en4 = self.encoder_block4(F.max_pool2d(en3, kernel_size=2, stride=2))

    # BottleNeck
    btlneck = self.bottleneck(F.max_pool2d(en4, kernel_size=2, stride=2))

    # Decoder
    dec4 = self.up_sample4(btlneck)
    dec4 = torch.cat((dec4, en4), dim=1)
    dec4 = self.decoder_block4(dec4)

    dec3 = self.up_sample3(dec4)
    dec3 = torch.cat((dec3, en3), dim=1)
    dec3 = self.decoder_block3(dec3)

    dec2 = self.up_sample2(dec3)
    dec2 = torch.cat((dec2, en2), dim=1)
    dec2 = self.decoder_block2(dec2)

    dec1 = self.up_sample1(dec2)
    dec1 = torch.cat((dec1, en1), dim=1)
    dec1 = self.decoder_block1(dec1)


    # Output

    output = self.final_layer(dec1)

    return output