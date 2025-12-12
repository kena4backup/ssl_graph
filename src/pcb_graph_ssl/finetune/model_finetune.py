import torch
from torch_geometric import data

class FinetuneModel(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module, last_mlp: torch.nn.Module):
        super().__init__()
        self.encoder = encoder
        self.last_mlp = last_mlp

    def forward(self, data:data.Data) -> torch.Tensor:
        x = self.encoder(data)
        x = self.last_mlp(x)
        return x
