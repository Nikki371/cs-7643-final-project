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

import torch
import torch.nn as nn


def hello_do_you_copy():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print("Roger that from my_model.py!")


class MyModel(nn.Module):
    def __init__(self, in_channels=10, pad_size=32):
        super().__init__()
        self.pad_size = pad_size

        # from a2
        # Receptive layers from large to small
        # 3 x 32 x 32
        self.covn1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=32,
            kernel_size=3,
            padding=1,
        )
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        # (32+2-3)/1 + 1 = 32
        # (32/2) = 16 from pooling
        # 32 x 16 x 16
        self.covn2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        # 64 x 8 x 8
        self.covn3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1,
        )
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.up1 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )

        self.up2 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )

        self.up3 = nn.ConvTranspose2d(
            32, in_channels, kernel_size=2, stride=2
        )

    def forward(self, x):
        outs = None
        #############################################################################
        # TODO: Implement forward pass of the network                               #
        #############################################################################
        outs = self.covn1(x)
        outs = self.bn1(outs)
        outs = self.relu1(outs)
        outs = self.pool1(outs)

        outs = self.covn2(outs)
        outs = self.bn2(outs)
        outs = self.relu2(outs)
        outs = self.pool2(outs)

        outs = self.covn3(outs)
        outs = self.bn3(outs)
        outs = self.relu3(outs)
        outs = self.pool3(outs)

        outs = self.up1(outs)
        outs = self.up2(outs)
        outs = self.up3(outs)

        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################
        return outs
