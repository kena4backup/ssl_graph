import torch
from torch.nn import Module, ReLU, Sequential, Linear, ModuleList, BatchNorm1d, Dropout
import torch.nn.functional as F
import torch_geometric.data as Data
import torch_geometric.nn as nn
from torch_geometric.nn.pool import global_mean_pool
from typing import Callable, Union


def make_mlp(in_dim : int, hidden_dims :  Union[int , list[int]],
              activation: Callable[[], Module] = ReLU,
              batchnorm :bool = False, dropout : torch.float = 0) -> Sequential:
    """Helper to build the small MLP used inside GINConv blocks."""
    if isinstance(hidden_dims, int):
        hidden_dims = [hidden_dims]*2

    dims = [in_dim, *hidden_dims]
    layers = []
    for i in range(len(dims) - 1):
        in_d, out_d = dims[i], dims[i + 1]
        layers.append(Linear(in_d, out_d))
        if batchnorm:
            layers.append(BatchNorm1d(out_d))
        layers.append(activation())
        if dropout > 0:
                layers.append(Dropout(dropout))
    net = Sequential(*layers)
    return net
def base_mlp(in_dim : int, hidden_dims : list[int],
              activation: Callable[[], Module] = ReLU,
              ) -> Sequential:
    """Helper to build a simple MLP."""
    if isinstance(hidden_dims, int):
        hidden_dims = [hidden_dims]*2
    
    linears =[
        Linear(in_dim, hidden_dims[0]),
        activation(),
        Linear(hidden_dims[0], hidden_dims[1]),
            ]

    return Sequential(*linears)

class SimpleGIN(Module):
    def __init__(self, in_channels : int, hidden_channels: Union[int, list[int]], num_layers : int,
                num_classes : int, train_eps: bool = True, drop_prob: float = 0.5, last_mlp_layer: bool = True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.drop_prob = drop_prob
        self.last_mlp_layer = last_mlp_layer        

        if isinstance(self.hidden_channels, int) :
            self.hidden_channels = [self.hidden_channels] * num_layers
        elif  isinstance(self.hidden_channels, list) and len(self.hidden_channels) == 1:
            self.hidden_channels = self.hidden_channels * num_layers

        if isinstance(self.hidden_channels, list) and len(self.hidden_channels) != num_layers:
            raise ValueError("Length of hidden_channels list must match num_layers")
        
        print(f"Using hidden_channels: {self.hidden_channels} for {num_layers} layers.")
        
        dims = [in_channels, *self.hidden_channels]


        self.convs = ModuleList()
        self.bns = ModuleList()
        for i in range(num_layers):
            in_channels = dims[i]
            hidden_channel = dims[i + 1]
            # print(make_mlp(in_channels, hidden_channel))
            self.convs.append(nn.GINConv(base_mlp(in_dim=in_channels, hidden_dims=hidden_channel), train_eps=train_eps))
            self.bns.append(BatchNorm1d(hidden_channel))
        hidden = sum(self.hidden_channels)  # total hidden size across all layers´
        if self.last_mlp_layer:
            self.lin1 = Linear(hidden, dims[-1])
            self.lin2 = Linear(dims[-1], num_classes)

    def reset_parameters(self):

        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()

    def forward(self, data: Data.Batch) -> torch.Tensor:
        '''
        Docstring for forward
        
        :param data: A batch of graphs collated by the DataLoader
        :type data: torch_geometric.data.Batch
        '''
        xs = []
        x , edge_index, batch = data.x, data.edge_index, data.batch
        for conv, bn in zip(self.convs, self.bns):
            x =conv(x, edge_index)
            x = bn(x)
            xs += [x]
        
        x = global_mean_pool(torch.cat(xs, dim=1), batch)
        if self.last_mlp_layer:
            x = F.relu(self.lin1(x))
            x = F.dropout(x, p=self.drop_prob, training=self.training)
            x = F.log_softmax(self.lin2(x), dim=-1)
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
