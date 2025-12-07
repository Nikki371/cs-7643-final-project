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

        trains = task["train"]
        tests = task["test"]

        train_inputs, train_outputs = self._get_onehots(trains)
        test_inputs, test_outputs = self._get_onehots(tests)
        self.orig_test_inputs, self.orig_test_outputs = test_inputs, test_outputs
        self.orig_train_inputs, self.orig_train_outputs = train_inputs, train_outputs

        arc_gen = task["arc-gen"]
        self.orig_arc_inputs, self.orig_arc_outputs = self._get_onehots(arc_gen)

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

        self.input_shapes = [(len(t['input']), len(t['input'][0])) for t in task]
        self.output_shapes = [(len(t['output']), len(t['output'][0])) for t in task]

        max_in_h = max(shape[0] for shape in self.input_shapes)
        max_in_w = max(shape[1] for shape in self.input_shapes)
        self.input_shape = (max_in_h, max_in_w)
        if self.pad_size != 0:
            max_in_h, max_in_w = self.pad_size, self.pad_size
        input_padded = torch.zeros((N, max_in_h, max_in_w), dtype=torch.long)

        max_out_h = max(shape[0] for shape in self.output_shapes)
        max_out_w = max(shape[1] for shape in self.output_shapes)
        self.output_shape = (max_out_h, max_out_w)
        if self.pad_size != 0:
            max_out_h, max_out_w = self.pad_size, self.pad_size
        output_padded = torch.zeros((N, max_out_h, max_out_w), dtype=torch.long)


        for i in range(N):
            x = torch.tensor(task[i]['input'], dtype=torch.long)
            y = torch.tensor(task[i]['output'], dtype=torch.long)

            Hx, Wx = x.shape
            input_padded[i, :min(Hx, max_in_h), :min(Wx, max_in_w)] = x[:max_in_h, :max_in_w]

            Hy, Wy = y.shape
            output_padded[i, :min(Hy, max_out_h), :min(Wy, max_out_w)] = y[:max_out_h, :max_out_w]

        input_onehot = F.one_hot(input_padded, num_classes=self.in_channels).permute(0, 3, 1, 2).float()
        output_onehot = F.one_hot(output_padded, num_classes=self.in_channels).permute(0, 3, 1, 2).float()

        return input_onehot, output_onehot