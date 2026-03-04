import torch
from torch_geometric import data
from torch_geometric.nn.pool import global_mean_pool
from torch.nn import Module, Sequential, Linear, ReLU, Dropout


class FinetuneModel(Module):
    """Wraps a pre-trained GIN encoder with an MLP classification head.
    
    The encoder (SimpleGIN with last_mlp_layer=False) returns per-node
    embeddings with JK concatenation (shape: num_nodes, sum(hidden_channels)).
    This model pools them to graph-level then passes through the MLP head.
    """

    def __init__(self, encoder: Module, last_mlp: Module, freeze_encoder: bool = False):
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

    def forward(self, data: data.Data) -> torch.Tensor:
        # encoder returns per-node JK embeddings (num_nodes, sum(hidden_channels))
        if self.freeze_encoder:
            with torch.no_grad():
                x = self.encoder(data)
        else:
            x = self.encoder(data)
        # Pool to graph-level
        x = global_mean_pool(x, data.batch)
        # Classification head → raw logits
        x = self.last_mlp(x)
        return x


def make_mlp_head(in_dim: int, hidden_dims: list[int], dropout: float = 0.5) -> Sequential:
    """Simple 2-layer MLP for classification head (no activation on output).
    
    :param in_dim: Input dimension (sum of encoder hidden_channels)
    :param hidden_dims: [hidden_dim, num_classes]
    :param dropout: Dropout probability between layers
    """
    layers = [
        Linear(in_dim, hidden_dims[0]),
        ReLU(),
        Dropout(p=dropout),
        Linear(hidden_dims[0], hidden_dims[1])
    ]
    return Sequential(*layers)
