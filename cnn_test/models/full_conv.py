import math

import torch
import torch.nn as nn

class FullConv(nn.Module):
    def __init__(self, in_channels=10, hidden_channels=[32, 64, 128, 256], input_shape=(3,3), target_shape=(9,9)):
        super().__init__()
        self.input_shape = input_shape
        self.target_shape = target_shape
        print(input_shape)

        layers = []
        prev_ch = in_channels
        for h in hidden_channels:
            layers.append(nn.Conv2d(prev_ch, h, kernel_size=3, padding=1))
            # layers.append(nn.BatchNorm2d(h))
            # nn.GroupNorm(num_groups=8, num_channels=h)
            layers.append(nn.ReLU())
            prev_ch = h
        self.encoder = nn.Sequential(*layers)

        self.bottleneck = nn.Conv2d(prev_ch, prev_ch, kernel_size=1)

        self.decoder = nn.Conv2d(prev_ch, in_channels, kernel_size=3, padding=1)


    def forward(self, x):
        # x = None
        #############################################################################
        # TODO: Implement forward pass of the network                               #
        #############################################################################

        # print("63:", x.shape)

        if x.size(2) != self.target_shape[0] or x.size(3) != self.target_shape[1]:
            x = nn.functional.interpolate(x, size=self.target_shape, mode='nearest')
        # print("73:", x.shape)
        x = self.encoder(x)
        # print("65:", x.shape)
        x = self.bottleneck(x)
        # print("67:", x.shape)
        x = self.decoder(x)
        # print("69:", x.shape)

        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################
        return x


# class FullConv(nn.Module):
#     def __init__(self, in_channels=10, hidden_channels=[32, 64, 128, 256, 512], input_shape=(3,3), target_shape=(9,9)):
#         super().__init__()
#         self.target_shape = target_shape
#
#         layers = []
#         prev_ch = in_channels
#         for h in hidden_channels:
#             layers.append(nn.Conv2d(prev_ch, h, kernel_size=3, padding=1))
#             layers.append(nn.ReLU())
#             prev_ch = h
#
#         self.encoder = nn.Sequential(*layers)
#         self.bottleneck = nn.Conv2d(prev_ch, prev_ch, kernel_size=1)
#
#         self.decoder = nn.Conv2d(prev_ch, in_channels * 3 * 3, kernel_size=3, padding=1)
#         self.pixel_shuffle = nn.PixelShuffle(3)
#
#     def forward(self, x):
#         x = self.encoder(x)
#         x = self.bottleneck(x)
#         x = self.decoder(x)
#         x = self.pixel_shuffle(x)
#         return x