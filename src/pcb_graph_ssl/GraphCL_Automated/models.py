import torch
from torch_geometric import data
from typing import Callable, Union
from torch.nn import Module, Sequential, Linear, ReLU, BatchNorm1d, ModuleList
import torch.nn.functional as F
from torch_geometric.nn.pool import global_mean_pool
import torch_geometric.data as Data
import torch_geometric.nn as nn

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
        activation(),
        BatchNorm1d(hidden_dims[1]),
            ]

    return Sequential(*linears)

class SimpleGIN(Module):
    def __init__(self, in_channels : int, hidden_channels: Union[int, list[int]], num_layers : int,
                num_classes : int, train_eps: bool = True, drop_prob: float = 0.5, last_mlp_layer: bool = True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.drop_prob = drop_prob
        self.last_mlp_layer = last_mlp_layer

        if isinstance(self.hidden_channels, int):
            self.hidden_channels = [self.hidden_channels] * num_layers
        if isinstance(self.hidden_channels, list) and len(self.hidden_channels) != num_layers:
            raise ValueError("Length of hidden_channels list must match num_layers")
        
        dims = [in_channels, *self.hidden_channels]


        self.convs = ModuleList()
        for i in range(num_layers):
            in_channels = dims[i]
            hidden_channel = dims[i + 1]
            # print(make_mlp(in_channels, hidden_channel))
            self.convs.append(nn.GINConv(base_mlp(in_dim=in_channels, hidden_dims=hidden_channel), train_eps=train_eps))
       
        hidden = sum(self.hidden_channels)  # total hidden size across all layers´
        if self.last_mlp_layer:
            self.lin1 = Linear(hidden, dims[-1])
            self.lin2 = Linear(dims[-1], num_classes)

    def reset_parameters(self):

        for conv in self.convs:
            conv.reset_parameters()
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
        for conv in self.convs:
            x =conv(x, edge_index)
            xs += [x]
        
        x = global_mean_pool(torch.cat(xs, dim=1), batch)
        if self.last_mlp_layer:
            x = F.relu(self.lin1(x))
            x = F.dropout(x, p=self.drop_prob, training=self.training)
            x = F.log_softmax(self.lin2(x), dim=-1)
        return x


class Pre_train_graphcl_auto(Module):
    def __init__(self, encoder: Module):
        super().__init__()
        ''' Pre-training model that combines an encoder and a projection head. 
            encoder : object GNN encoder model.'''
        self.encoder = encoder
        hidden = sum(encoder.hidden_channels) 
        self.proj_head =  ModuleList([Sequential(Linear(hidden, encoder.hidden_channels[-1]), ReLU(inplace=True), Linear(encoder.hidden_channels[-1], 5)) for _ in range(5)])
    def forward(self, data: data.Batch, n_aug: int) -> torch.Tensor:
        x = self.encoder(data)
        x = self.proj_head[n_aug](x)
        return x
    
    def get_encoder(self) -> Module:
        return self.encoder
    
