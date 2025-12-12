from pcb_graph_ssl.dataset import PCBDataset
from torch.nn import Module
import torch
from torch_geometric import data


class Pre_train_SSL_Model(Module):
    def __init__(self, encoder: Module, proj_head: Module):
        super().__init__()
        ''' Pre-training model that combines an encoder and a projection head. 
            encoder : object GNN encoder model.'''
        self.encoder = encoder
        self.proj_head = proj_head
    def forward(self, data : data.Batch) -> torch.Tensor:
        x = self.encoder(data)
        x = self.proj_head(x)
        return x
    
    def get_encoder(self) -> Module:
        return self.encoder
    

