import torch
import torch.nn.functional as F
import torch_geometric.data as Data
from torch_geometric import data
from typing import Callable, Union
from torch.nn import Module, Sequential, Linear, ReLU, BatchNorm1d, ModuleList
from torch_geometric.nn import GINConv
from torch_geometric.nn.pool import global_mean_pool


class SimpleGIN(Module):
    """GIN encoder for GraphMAE pre-training.
    
    When last_mlp_layer=False (default), forward() returns per-node JK
    concatenated embeddings (shape: num_nodes, sum(hidden_channels)).
    Pooling is NOT done here — it is the responsibility of the downstream
    wrapper (FinetuneModel or PreModel).
    
    When last_mlp_layer=True, a final linear projection is applied to
    per-node embeddings.
    """

    def __init__(self, in_channels: int, hidden_channels: Union[int, list[int]],
                 num_layers: int, num_classes: int = 0, dropout: float = 0.5,
                 last_mlp_layer: bool = False, last_dim: int = None):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.last_mlp_layer = last_mlp_layer
        self.last_dim = last_dim

        # Normalize hidden_channels to a list of length num_layers
        if isinstance(hidden_channels, int):
            self.hidden_channels = [hidden_channels] * num_layers
        else:
            assert len(hidden_channels) == num_layers, \
                f"hidden_channels list length ({len(hidden_channels)}) must equal num_layers ({num_layers})"
            self.hidden_channels = hidden_channels

        # First GINConv layer: in_channels → hidden_channels[0]
        self.conv1 = GINConv(
            Sequential(
                Linear(in_channels, self.hidden_channels[0]),
                ReLU(),
                Linear(self.hidden_channels[0], self.hidden_channels[0]),
                ReLU(),
                BatchNorm1d(self.hidden_channels[0]),
            ),
            train_eps=True,
        )

        # Remaining GINConv layers: hidden_channels[i-1] → hidden_channels[i]
        self.convs = ModuleList()
        for i in range(1, num_layers):
            self.convs.append(
                GINConv(
                    Sequential(
                        Linear(self.hidden_channels[i - 1], self.hidden_channels[i]),
                        ReLU(),
                        Linear(self.hidden_channels[i], self.hidden_channels[i]),
                        ReLU(),
                        BatchNorm1d(self.hidden_channels[i]),
                    ),
                    train_eps=True,
                )
            )

        # Optional final projection (per-node)
        if self.last_mlp_layer:
            jk_dim = sum(self.hidden_channels)
            out_dim = self.last_dim if self.last_dim is not None else num_classes
            self.lin = Linear(jk_dim, out_dim)

    def reset_parameters(self):
        self.conv1.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        if self.last_mlp_layer:
            self.lin.reset_parameters()

    def forward(self, data: Data.Batch) -> torch.Tensor:
        """Returns per-node JK concatenated embeddings.
        Shape: (num_nodes, sum(hidden_channels)) or (num_nodes, last_dim) if last_mlp_layer=True.
        NO global pooling is done here.
        """
        x, edge_index = data.x, data.edge_index

        # First layer
        x = self.conv1(x, edge_index)
        xs = [x]

        # Remaining layers
        for conv in self.convs:
            x = conv(x, edge_index)
            xs += [x]

        # Jumping Knowledge concatenation (per-node)
        x = torch.cat(xs, dim=1)

        if self.last_mlp_layer:
            x = self.lin(x)

        return x



