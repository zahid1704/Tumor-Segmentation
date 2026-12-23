
# import libraries
import torch
import torch.nn as nn
import torch.nn.functional as F


# Baseline U-net architecture
import torch
import torch.nn as nn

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

# Self Attention for Bottleneck

class SelfAttentionForBottleNeck(nn.Module):
  def __init__(self, in_channels=1024, attention_dim=256):
    super().__init__()
    # Layer Normalization
    self.layer_norm = nn.LayerNorm(in_channels)

    self.layer_norm = nn.LayerNorm(in_channels)

    # Linear projection for Q,K,V
    self.query = nn.Linear(in_channels, attention_dim)
    self.key = nn.Linear(in_channels, attention_dim)
    self.value = nn.Linear(in_channels, attention_dim)

    # output projection
    self.output_projection = nn.Linear(attention_dim, in_channels)

    # softmax
    self.softmax = nn.Softmax(dim=-1)


  def forward(self, x):
      # input shape
    B, C, H, W = x.shape

      # Convert spatial feature map into a sequence of tokens
    x_flattened = x.flatten(start_dim=2).transpose(1, 2)

    residual = x_flattened
    x_flattened = self.layer_norm(x_flattened)



      # Calculate Q,K,V also projected down to (900,256)
    Q = self.query(x_flattened)
    K = self.key(x_flattened)
    V = self.value(x_flattened)

    attention_score = Q @ K.transpose(-2,-1) # (900,900)

    attention_score = attention_score/(K.shape[-1] ** 0.5) # scaling down to reduce exploding dot product

    attention_weights = self.softmax(attention_score) # (900,900)

    output = attention_weights @ V # (900,256)

    output = self.output_projection(output) # (900,1024)
    output = output + residual # residual connection

    final_output = output.reshape(B, C, H, W)

    return final_output


#Convolution for bottleneck

class BottleneckStage(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.conV_1 = nn.Sequential(
              nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
              nn.BatchNorm2d(out_channels),
              nn.ReLU(),
                 )
    self.self_attention = SelfAttentionForBottleNeck(in_channels=out_channels, attention_dim=256)


  def forward(self, x):
      x = self.conV_1(x)
      x = self.self_attention(x)
      return x


# Attention Gate

class AttentionGate(nn.Module):
  def __init__(self, in_channels):
    super().__init__()

    # single channel pointwise convolution
    self.pointwise_conv = nn.Conv2d(in_channels=in_channels, out_channels=1, kernel_size=1)
    self.relu = nn.ReLU()
    self.sigmoid = nn.Sigmoid()


  def forward(self, x, g):

    # elementwise addition of encoder and decoder results followed by ReLU activation
    combined = x + g
    combined = self.relu(combined)

    # Generate single-channel attention map  and Normalize it between 0 to 1 using sigmoid.
    attention_map = self.pointwise_conv(combined)
    attention_map = self.sigmoid(attention_map)

    # Apply spatial attention to original encoder features
    output = x * attention_map

    return output





# 2. U-Net Architecture

class U_Net(nn.Module):

  def __init__(self, in_channels=3, num_classes=2):
    super().__init__()
    # Encoder
    self.encoder_block1 = DoubleConV(in_channels, 64)
    self.encoder_block2 = DoubleConV(64, 128, dropout_p=0.2)
    self.encoder_block3 = DoubleConV(128, 256, dropout_p=0.3)
    self.encoder_block4 = DoubleConV(256, 512)

    # BottleNeck

    self.bottleneck = BottleneckStage(512, 1024)

    # Decoder
    self.up_sample4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
    self.decoder_block4 = DoubleConV(1024, 512)
    self.up_sample3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
    self.decoder_block3 = DoubleConV(512, 256, dropout_p=0.3)
    self.up_sample2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
    self.decoder_block2 = DoubleConV(256, 128, dropout_p=0.2)
    self.up_sample1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
    self.decoder_block1 = DoubleConV(128, 64)


    #final output layer
    self.final_layer = nn.Conv2d(64, num_classes, kernel_size=1)

    # attention gate only for first two skip connection
    self.attention_gate1 = AttentionGate(64)
    self.attention_gate2 = AttentionGate(128)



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
    attend_en2 = self.attention_gate2(en2, dec2)
    dec2 = torch.cat((dec2, attend_en2), dim=1)
    dec2 = self.decoder_block2(dec2)

    dec1 = self.up_sample1(dec2)
    attend_en1 = self.attention_gate1(en1, dec1)
    dec1 = torch.cat((dec1, attend_en1), dim=1)
    dec1 = self.decoder_block1(dec1)


    # Output

    output = self.final_layer(dec1)

    return output