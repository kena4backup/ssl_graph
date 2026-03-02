import torch
import torch.nn.functional as F
import torch_geometric.data as Data
from torch_geometric import data
from typing import Callable, Union
from torch.nn import Module, Sequential, Linear, ReLU, BatchNorm1d, ModuleList
from torch_geometric.nn import GINConv
from torch_geometric.nn.pool import global_mean_pool


class SimpleGIN(Module):
    """GIN model following the standard architecture from
    'How Powerful are Graph Neural Networks?' (Xu et al., 2019).
    
    Supports flexible hidden_channels (int or list), optional MLP head,
    and configurable dropout.
    
    When last_mlp_layer=False (default for pre-training), forward() returns
    graph-level pooled embeddings (shape: batch_size, sum(hidden_channels)).
    
    When last_mlp_layer=True (for direct supervised), forward() returns
    raw logits (shape: batch_size, num_classes).
    """

    def __init__(self, in_channels: int, hidden_channels: Union[int, list[int]],
                 num_layers: int, num_classes: int, dropout: float = 0.5,
                 last_mlp_layer: bool = False):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.last_mlp_layer = last_mlp_layer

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

        # Jumping Knowledge: concatenate all layer outputs
        jk_dim = sum(self.hidden_channels)

        # Classifier head only when last_mlp_layer=True
        if self.last_mlp_layer:
            self.lin1 = Linear(jk_dim, self.hidden_channels[-1])
            self.lin2 = Linear(self.hidden_channels[-1], num_classes)

    def reset_parameters(self):
        self.conv1.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        if self.last_mlp_layer:
            self.lin1.reset_parameters()
            self.lin2.reset_parameters()

    def forward(self, data: Data.Batch) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # First layer
        x = self.conv1(x, edge_index)
        xs = [x]

        # Remaining layers
        for conv in self.convs:
            x = conv(x, edge_index)
            xs += [x]

        # Jumping Knowledge concatenation + global pooling
        x = global_mean_pool(torch.cat(xs, dim=1), batch)

        # Classifier head — outputs raw logits
        if self.last_mlp_layer:
            x = F.relu(self.lin1(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.lin2(x)

        return x


class Pre_train_graphcl_auto(Module):
    def __init__(self, encoder: Module):
        super().__init__()
        ''' Pre-training model that combines an encoder and a projection head. 
            encoder : object GNN encoder model.'''
        self.encoder = encoder
        hidden = sum(encoder.hidden_channels)
        self.proj_head = ModuleList([
            Sequential(
                Linear(hidden, encoder.hidden_channels[-1]),
                ReLU(inplace=True),
                Linear(encoder.hidden_channels[-1], 5),
            )
            for _ in range(5)
        ])

    def forward(self, data: data.Batch, n_aug: int) -> torch.Tensor:
        x = self.encoder(data)
        x = self.proj_head[n_aug](x)
        return x

    def get_encoder(self) -> Module:
        return self.encoder

