import torch
from torch_geometric import data
from torch.nn import Module, Sequential, Linear, ReLU, Dropout
class FinetuneModel(Module):
    def __init__(self, encoder: Module, last_mlp: Module, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.last_mlp = last_mlp
        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, data:data.Data) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                x = self.encoder(data)
        else:
            x = self.encoder(data)
        x = self.last_mlp(x)
        return x
    
def make_mlp_head(in_dim : int, hidden_dims : list[int], dropout : float = 0.5) -> Sequential:
    """Simple 2-layer MLP for classification head (no activation on output)."""
    
    # hidden_dims should be [hidden_dim, output_dim]
    layers = [
        Linear(in_dim, hidden_dims[0]),
        ReLU(),
        Dropout(p=dropout),
        Linear(hidden_dims[0], hidden_dims[1])
    ]
    return Sequential(*layers)
