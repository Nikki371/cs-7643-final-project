"""
MyModel model.  (c) 2021 Georgia Tech

Copyright 2021, Georgia Institute of Technology (Georgia Tech)
Atlanta, Georgia 30332
All Rights Reserved

Template code for CS 7643 Deep Learning

Georgia Tech asserts copyright ownership of this template and all derivative
works, including solutions to the projects assigned in this course. Students
and other users of this template code are advised not to share it with others
or to make it available on publicly viewable websites including repositories
such as Github, Bitbucket, and Gitlab.  This copyright statement should
not be removed or edited.

Sharing solutions with current or future students of CS 7643 Deep Learning is
prohibited and subject to being investigated as a GT honor code violation.

-----do not edit anything above this line---
"""
import math

import torch
import torch.nn as nn


def hello_do_you_copy():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print("Roger that from my_model.py!")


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