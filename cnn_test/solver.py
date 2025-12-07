"""
Solver Class.  (c) 2021 Georgia Tech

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

import time
import copy
import pathlib
import os

import numpy as np
import torch
import torchvision
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from torch.utils.data import Dataset

from TaskDataset import TaskDataset
from losses.exact_match_loss import ExactMatchCELoss
from models import TwoLayerNet, VanillaCNN, MyModel, resnet32, FullConv, UNet, Transformer, Attention, Uber, Minimal
from losses import FocalLoss, reweight

class ARCWrapper(torch.utils.data.Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = torch.argmax(Y, dim=1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]



class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Solver(object):
    def __init__(self, **kwargs):
        self.path_prefix = kwargs.pop("path_prefix", ".")
        self.imbalance = kwargs.pop("imbalance", "regular")
        self.batch_size = kwargs.pop("batch_size", 128)
        self.model_type = kwargs.pop("model", "MyModel")
        self.device = kwargs.pop("device", "cpu")
        self.loss_type = kwargs.pop("loss_type", "CE")
        self.lr = kwargs.pop("learning_rate", 0.0001)
        self.momentum = kwargs.pop("momentum", 0.9)
        self.reg = kwargs.pop("reg", 0.0005)
        self.beta = kwargs.pop("beta", 0.9999)
        self.gamma = kwargs.pop("gamma", 1.0)
        self.steps = kwargs.pop("steps", [6, 8])
        self.epochs = kwargs.pop("epochs", 10)
        self.warmup = kwargs.pop("warmup", 0)
        self.save_best = kwargs.pop("save_best", True)
        self.train_file = kwargs.pop("train_file", "../datasets/small_20/tasks/task001.json")
        self.pad_size = kwargs.pop("pad_size", 32)
        self.beta = kwargs.pop("beta", 0.9999)
        self.loss_alpha = kwargs.pop("loss_alpha", 2.0)
        hidden_channels = kwargs.pop("hidden_channels", [32, 64, 128])

        self.dataset = TaskDataset(
            task_file=self.train_file,
            use_arc_gen=True,
            pad_size=self.pad_size,
            in_channels=10
        )

        self.train_loader = DataLoader(
            ARCWrapper(self.dataset.train_input, self.dataset.train_output),
            batch_size=self.batch_size,
            shuffle=True
        )

        self.val_loader = DataLoader(
            ARCWrapper(self.dataset.test_input, self.dataset.test_output),
            batch_size=self.batch_size,
            shuffle=False
        )

        # single_X = self.dataset.train_input[:1]
        # single_Y = self.dataset.train_output[:1]
        #
        # self.train_loader = DataLoader(ARCWrapper(single_X, single_Y), batch_size=1, shuffle=True)
        #
        # self.val_loader = DataLoader(ARCWrapper(single_X, single_Y), batch_size=1, shuffle=True)

        if self.model_type == "TwoLayerNet":
            self.model = TwoLayerNet(3072, 256, 10)
        elif self.model_type == "VanillaCNN":
            self.model = VanillaCNN()
        elif self.model_type == "MyModel":
            self.model = MyModel(in_channels=10,
                input_shape=self.dataset.input_shape[-2:],
                target_shape=self.dataset.output_shape[-2:])
        elif self.model_type == "FullConv":
            self.model = FullConv(in_channels=10,
                input_shape=self.dataset.input_shape[-2:],
                target_shape=self.dataset.output_shape[-2:])
        elif self.model_type == "UNet":
            self.model = UNet(in_channels=10,
                hidden_channels=hidden_channels,
                input_shape=self.dataset.input_shape[-2:],
                target_shape=self.dataset.output_shape[-2:])
        elif self.model_type == "Transformer":
            self.model = Transformer(in_channels=10,
                input_shape=self.dataset.input_shape[-2:],
                target_shape=self.dataset.output_shape[-2:])
        elif self.model_type == "Attention":
            self.model = Attention(in_channels=10,
                input_shape=self.dataset.input_shape[-2:],
                target_shape=self.dataset.output_shape[-2:])
        elif self.model_type == "Uber":
            self.model = Uber(in_channels=10,
                input_shape=self.dataset.input_shape[-2:],
                target_shape=self.dataset.output_shape[-2:])
        elif self.model_type == "Minimal":
            self.model = Minimal(in_channels=10,
                input_shape=self.dataset.input_shape[-2:],
                target_shape=self.dataset.output_shape[-2:])
        elif self.model_type == "ResNet-32":
            self.model = resnet32()

        print(self.model)
        self.model = self.model.to(self.device)

        if self.loss_type == "CE":
            self.criterion = nn.CrossEntropyLoss()
        elif self.loss_type == "CE_exact":
            self.criterion = ExactMatchCELoss(alpha=self.loss_alpha)
        else:
            per_cls_weights = None
            self.criterion = FocalLoss(weight=per_cls_weights, gamma=self.gamma)

        print(f"Using loss {self.loss_type}")
        self.criterion.to(self.device)

        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            self.lr,
            momentum=self.momentum,
            weight_decay=self.reg,
        )

        self.history = {
            "train_loss": [],
            "train_pixel_acc": [],
            "train_exact_acc": [],
            "val_pixel_acc": [],
            "val_exact_acc": [],
        }

        self._reset()

    def _reset(self):
        self.best = -0.1
        self.best_cm = None
        self.best_model = None

    def train(self):
        for epoch in range(self.epochs):
            self._adjust_learning_rate(epoch)

            # train loop
            train_loss, train_pix, train_exact = self._train_step(epoch)

            # validation loop
            val_pix, val_exact = self._evaluate(epoch)

            self.history["train_loss"].append(train_loss)
            self.history["train_pixel_acc"].append(train_pix)
            self.history["train_exact_acc"].append(train_exact)
            self.history["val_pixel_acc"].append(val_pix)
            self.history["val_exact_acc"].append(val_exact)

            if val_pix > self.best:
                self.best = val_pix
                self.best_model = copy.deepcopy(self.model)

        print("Best Prec Acccuracy: {:.4f}".format(self.best))

        if self.save_best:
            basedir = pathlib.Path(__file__).parent.resolve()
            torch.save(
                self.best_model.state_dict(),
                str(basedir) + "/checkpoints/" + self.model_type.lower() + ".pth",
            )

    def _train_step(self, epoch):
        iter_time = AverageMeter()
        losses = AverageMeter()
        acc = AverageMeter()
        acc2 = AverageMeter()

        self.model.train()

        for idx, (data, target) in enumerate(self.train_loader):
            # print(f"epoch={epoch} idx={idx}")
            start = time.time()

            data = data.to(self.device)
            target = target.to(self.device)

            debug = (epoch == 99 and idx == -1)
            out, loss = self._compute_loss_update_params(data, target, debug=debug)

            batch_acc = self._check_accuracy(out, target)
            batch_acc2 = self._check_exact_accuracy(out, target)

            losses.update(loss.item(), out.shape[0])
            acc.update(batch_acc, out.shape[0])
            acc2.update(batch_acc2, out.shape[0])

            iter_time.update(time.time() - start)
            if epoch % 10 == 0:
                if idx % 10 == 0:
                    print(
                        (
                            "Epoch: [{0}][{1}/{2}]\t"
                            "Time {iter_time.val:.3f} ({iter_time.avg:.3f})\t"
                            "Loss {loss.val:.4f} ({loss.avg:.4f})\t"
                            "Pixel Prec {top1.val:.4f} ({top1.avg:.4f})\t"
                            "Exact Prec {top2.val:.4f} ({top2.avg:.4f})\t"
                        ).format(
                            epoch,
                            idx,
                            len(self.train_loader),
                            iter_time=iter_time,
                            loss=losses,
                            top1=acc,
                            top2=acc2,
                        )
                    )
        return losses.avg, acc.avg, acc2.avg

    def _evaluate(self, epoch):
        iter_time = AverageMeter()
        losses = AverageMeter()
        acc = AverageMeter()
        acc2 = AverageMeter()

        self.model.eval()

        # evaluation loop
        for idx, (data, target) in enumerate(self.val_loader):
            start = time.time()

            data = data.to(self.device)
            target = target.to(self.device)

            out, loss = self._compute_loss_update_params(data, target)

            batch_acc = self._check_accuracy(out, target)
            batch_exact_acc = self._check_exact_accuracy(out, target)

            losses.update(loss.item(), data.size(0))
            acc.update(batch_acc, data.size(0))
            acc2.update(batch_exact_acc, data.size(0))
            iter_time.update(time.time() - start)

            if epoch % 10 == 0:
                if idx % 10 == 0:
                    print(
                        f"Epoch: [{epoch}][{idx}/{len(self.val_loader)}] "
                        f"Time {iter_time.val:.3f} ({iter_time.avg:.3f}) "
                        f"Loss {losses.val:.4f} ({losses.avg:.4f}) "
                        f"Pixel Acc {acc.val:.4f} ({acc.avg:.4f}) "
                        f"Exact Acc {acc2.val:.4f} ({acc2.avg:.4f})"
                    )


        if epoch % 10 == 0:
            print("* Prec : {top1.avg:.4f}\n".format(top1=acc))
        # print(acc2.avg)
        return acc.avg, acc2.avg

    def _check_accuracy(self, output, target):
        """Computes the precision@k for the specified values of k"""
        # Pixel acc
        pred_labels = torch.argmax(output, dim=1)  # [B, H, W]
        correct = (pred_labels == target).float().sum()
        total = torch.numel(target)
        return (correct / (total + 1e-12)).item()

    def _check_exact_accuracy(self, output, target):
        #Exact acc
        pred = torch.argmax(output, dim=1)
        matches = (pred == target).view(target.size(0), -1).all(dim=1)
        return matches.float().mean().item()

    def _compute_loss_update_params(self, data, target, debug = False):
        output = None
        loss = None
        if self.model.training:
            #############################################################################
            # TODO: Complete the body of training loop                                  #
            #       1. forward data batch to the model                                  #
            #       2. Compute batch loss                                               #
            #       3. Compute gradients and update model parameters                    #
            #############################################################################

            output = self.model(data)
            if debug:
                torch.set_printoptions(threshold=torch.inf)
                print(f"\toutput={output[0]}\n\n\ttarget={target[0]}")
                print(f"{output.shape} vs {target.shape}")
            loss = self.criterion(output, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            #############################################################################
            #                              END OF YOUR CODE                             #
            #############################################################################
        else:
            #############################################################################
            # TODO: Complete the body of testing  loop                                  #
            #       HINT: torch.no_grad()                                               #
            #############################################################################
            with torch.no_grad():
                output = self.model.forward(data)
                loss = self.criterion(output, target)
            #############################################################################
            #                              END OF YOUR CODE                             #
            #############################################################################

        return output, loss

    def _adjust_learning_rate(self, epoch):
        epoch += 1
        if epoch <= self.warmup:
            lr = self.lr * epoch / self.warmup
        elif epoch > self.steps[1]:
            lr = self.lr * 0.01
        elif epoch > self.steps[0]:
            lr = self.lr * 0.1
        else:
            lr = self.lr
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def exact_match_loss(output, target, alpha=1.0):
        #Pixel
        ce_loss = nn.CrossEntropyLoss()(output, target)

        pred = torch.argmax(output, dim=1)
        exact_matches = (pred == target).view(target.size(0), -1).all(dim=1).float()
        em_loss = (1 - exact_matches).mean()

        return ce_loss + alpha * em_loss

    def run_test(self, inputs):
        self.model.eval()
        predictions = []
        predictions_raw = []
        with torch.no_grad():
            # for i in range(len(self.dataset.orig_test_inputs)):
            #     x = self.dataset.orig_test_inputs[i].unsqueeze(0).to(self.device)
            #     y = self.model(x)
            #     # print(f"y={y}")
            #     m = torch.argmax(y, dim=1).squeeze(0)
            #     # print(f"max={m}")
            #     predictions.append(m)
            for i in range(len(inputs)):
                x = inputs[i].unsqueeze(0).to(self.device)
                y = self.model(x)
                # print(f"y={y}")
                m = torch.argmax(y, dim=1).squeeze(0)
                # print(f"max={m}")
                predictions.append(m)
                predictions_raw.append(y)
        return predictions, predictions_raw
