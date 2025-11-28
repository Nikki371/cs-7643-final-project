import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

class TaskDataset(Dataset):

    def __init__(self, task_file,
                 use_arc_gen=True,
                 train_ratio=0.8,
                 pad_size=32,
                 random_state=12291996,
                 in_channels=10):
        self.pad_size = pad_size
        self.in_channels = in_channels
        with open(task_file, "r") as f:
            task = json.load(f)

        train_inputs, train_outputs = self._get_onehots(task["train"])
        test_inputs, test_outputs = self._get_onehots(task["test"])

        arc_gen = task["arc-gen"]
        if use_arc_gen and len(arc_gen) > 0:
            arc_gen_train, arc_gen_test = train_test_split(
                arc_gen,
                train_size=train_ratio,
                shuffle=True,
                random_state=random_state
            )

            arc_train_in, arc_train_out = self._get_onehots(arc_gen_train)
            arc_test_in, arc_test_out = self._get_onehots(arc_gen_test)

            # Concatenate extra examples
            train_inputs = torch.cat([train_inputs, arc_train_in], dim=0)
            train_outputs = torch.cat([train_outputs, arc_train_out], dim=0)

            test_inputs = torch.cat([test_inputs, arc_test_in], dim=0)
            test_outputs = torch.cat([test_outputs, arc_test_out], dim=0)

        self.train_input = train_inputs
        self.train_output = train_outputs
        self.test_input = test_inputs
        self.test_output = test_outputs

    def _get_onehots(self, task):
        N = len(task)

        input_padded = torch.zeros((N, self.pad_size, self.pad_size), dtype=torch.long)
        output_padded = torch.zeros((N, self.pad_size, self.pad_size), dtype=torch.long)

        for i in range(N):
            x = torch.tensor(task[i]['input'], dtype=torch.long)
            y = torch.tensor(task[i]['output'], dtype=torch.long)

            H, W = x.shape
            input_padded[i, :H, :W] = x

            H, W = y.shape
            output_padded[i, :H, :W] = y

        input_onehot = F.one_hot(input_padded, num_classes=self.in_channels).permute(0, 3, 1, 2).float()
        output_onehot = F.one_hot(output_padded, num_classes=self.in_channels).permute(0, 3, 1, 2).float()

        return input_onehot, output_onehot