import torch
from torch_geometric import data
from torch_geometric.nn.pool import global_mean_pool
from torch.nn import Module, Sequential, Linear, ReLU
class FinetuneModel(Module):
    def __init__(self, encoder: Module, last_mlp: Module):
        super().__init__()
        self.encoder = encoder
        self.last_mlp = last_mlp

    def forward(self, data:data.Data) -> torch.Tensor:
        x = self.encoder(data)
        batch = data.batch if hasattr(data, 'batch') else  ValueError("Input data must have a 'batch' attribute for global pooling.")
        x = global_mean_pool(x, batch)
        x = self.last_mlp(x)
        return x
    
def make_mlp_head(in_dim : int, hidden_dims : list[int]) -> Sequential:
    """Simple 2-layer MLP for classification head (no activation on output)."""
    
    # hidden_dims should be [hidden_dim, output_dim]
    layers = [
        Linear(in_dim, hidden_dims[0]),
        ReLU(),
        Linear(hidden_dims[0], hidden_dims[1])
    ]
    return Sequential(*layers)
