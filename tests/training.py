import torch


class Train(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.net = m

    def forward(self, ids, pos, mask):
        return self.net(
            ids, position_ids=pos, attention_mask=mask, use_cache=False
        ).logits
