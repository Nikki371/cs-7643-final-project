import torch
import torch.nn as nn
import torch.nn.functional as F


class ExactMatchCELoss(nn.Module):
    def __init__(self, weight=None, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.weight = weight
        self.ce = nn.CrossEntropyLoss(weight=self.weight)

    def forward(self, input, target):
        # Pixel
        ce_loss = self.ce(input, target)

        # Exact
        pred = torch.argmax(input, dim=1)
        exact_matches = (pred == target).view(target.size(0), -1).all(dim=1).float()
        em_loss = (1.0 - exact_matches).mean()
        # if em_loss != 1.0:
        #     print(em_loss)
        # print(f"ce_loss={ce_loss} em_loss={em_loss}")

        #Diff softmax
        # pred_prob = F.softmax(input, dim=1)
        # prob_target = pred_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        # # soft_em = prob_target.mean(dim=tuple(range(1, prob_target.dim())))
        # soft_em = prob_target.view(prob_target.size(0), -1).prod(dim=1)
        # em_loss = (1.0 - soft_em).mean()

        # Combine
        loss = ce_loss + self.alpha * em_loss
        # loss = em_loss
        return loss
