import json
from random import random

import torch.nn.functional as F
from sympy.printing.pytorch import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

class TaskDataset(Dataset):

    def __init__(self, task_file,
                 use_arc_gen=True,
                 train_ratio=0.8,
                 pad_size=32,
                 random_state=12291996):
        self.pad_size = pad_size
        with open(task_file, "r") as f:
            task = json.load(f)

        self.train = [
            self._process_pair(pair)
            for pair in task["train"]
        ]

        self.test = [
            self._process_pair(pair)
            for pair in task["test"]
        ]

        arc_gen = task["arc-gen"]
        if use_arc_gen and len(arc_gen) > 0:
            arc_gen_train, arc_gen_test = train_test_split(
                arc_gen,
                train_size=train_ratio,
                shuffle=True,
                random_state=random_state
            )
            self.train += [
                self._process_pair(pair)
                for pair in arc_gen_train
            ]
            self.test += [
                self._process_pair(pair)
                for pair in arc_gen_test
            ]

    def _process_pair(self, pair):
        input_tensor = self._get_tensor(pair["input"])
        output_tensor = self._get_tensor(pair["output"])
        return input_tensor, output_tensor

    def _get_tensor(self, task):
        H, W = len(task), len(task[0])
        x = torch.tensor(task, dtype=torch.long)
        x = F.one_hot(x, num_classes=10).float()
        x = x.permute(2, 0, 1)
        pad_H = self.pad_size - H
        pad_W = self.pad_size - W
        x = F.pad(x, (0, pad_W, 0, pad_H))
        return x