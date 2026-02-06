import torch
import numpy as np
from torch_geometric.data import Data
import torch.nn.functional as F
from typing import Optional
import random

from torch_geometric.utils import remove_self_loops, add_self_loops



def seed_everything(seed: int) -> None:
    """Sets the seed for generating random numbers in :pytorch:`PyTorch`,
    :obj:`numpy` and :python:`Python`.

    Args:
        seed (int): The desired seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_model(model: torch.nn.Module, model_path: str, weights_path: Optional[str] = None, description: Optional[str] = None) -> None:
    """
    Saves the entire model to the specified path.
    
    model: The model instance to save
    model_path: Path to save the model file
    weights_path: Path to save the model weights
    description: Optional description to save with the model
    """
    # Save full model
    if description:
        package = {'model': model, 'description': description}
        torch.save(package, model_path)
    else:
        torch.save(model, model_path)
    if weights_path is not None:
        torch.save(model.state_dict(), weights_path)
        print(f"Model saved to {model_path} and weights saved to {weights_path}")
    else:
        print(f"Model saved to {model_path}")

def drop_edge(graph, drop_rate, return_edges=False):
    if drop_rate <= 0:
        return graph
    
    graph_clone = graph.clone()


    # ng = dgl.graph((nsrc, ndst), num_nodes=n_node)
    # ng = ng.add_self_loop()

    #pyG format
    n_node = graph_clone.num_nodes
    edge_keep_mask = mask_edge(graph_clone, drop_rate)
    # print(f'before dropping edges, the graph_clone has {graph_clone.edge_index.size(1)} edges.')
    # print(f'Keep mask for edges: {edge_keep_mask} edges kept ({(1 - drop_rate) * 100:.1f}%)')
    new_edge_index = graph_clone.edge_index[:, edge_keep_mask]
    # print(f'After dropping edges, the graph_clone has {new_edge_index.size(1)} edges.')

    # ng = Data(edge_index=new_edge_index, num_nodes=n_node)
    # This ensures a clean slate before adding loops
    graph_clone.edge_index = new_edge_index

    if return_edges:
        dsrc = graph.edge_index[:, ~edge_keep_mask][0]
        ddst = graph.edge_index[:, ~edge_keep_mask][1]
        return graph_clone, (dsrc, ddst)
    return graph_clone

def mask_edge(graph, mask_prob):
    E = graph.edge_index.size(1)
    mask_rates = torch.full((E,), mask_prob)
    keep_idx = torch.bernoulli(1 - mask_rates)
    return keep_idx.bool()



def sce_loss(x, y, alpha=3):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)

    # loss =  - (x * y).sum(dim=-1)
    # loss = (x_h - y_h).norm(dim=1).pow(alpha)

    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)

    loss = loss.mean()
    return loss


def sig_loss(x, y):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)

    loss = (x * y).sum(1)
    loss = torch.sigmoid(-loss)
    loss = loss.mean()
    return loss