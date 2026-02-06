
import os
from pathlib import Path
import random
from typing import Optional

import torch
import numpy as np
from torch_geometric.data import Data
import torch.nn.functional as F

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


def load_model(
    model_path: str,
    model_class: Optional[torch.nn.Module] = None,  # e.g., Pre_train_SSL_Model
    model_kwargs: Optional[dict] = None  # e.g., {'in_channels': 5, 'hidden_channels': 32, ...}
            ) -> torch.nn.Module:
    """    
    model_path: Path to the saved model file
    model_class: The model class to instantiate (if loading state dict)
    model_kwargs: Keyword arguments for model_class constructor
    
    """
    # device: allow caller to control where the model/tensors are placed
    def _get_device(dev: Optional[torch.device]):
        if dev is not None:
            return dev
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        # Determine target device
        target_device = _get_device(None)

        # Load the file with mapping to the desired device to avoid CPU/GPU mismatch
        loaded = torch.load(model_path, map_location=target_device, weights_only=False)

        if isinstance(loaded, torch.nn.Module):
            print("Detected: Entire Model")
            encoder = loaded

        elif isinstance(loaded, dict):
            print("Detected: State Dictionary (Weights)")

            if model_class is None:
                raise ValueError("model_class must be provided when loading a state dict.")

            # Create new model instance
            encoder = model_class(**(model_kwargs or {}))

            # Handle different dictionary formats
            if 'state_dict' in loaded:
                encoder.load_state_dict(loaded['state_dict'])
            elif 'model_state_dict' in loaded:
                encoder.load_state_dict(loaded['model_state_dict'])
            else:
                encoder.load_state_dict(loaded)

        else:
            raise ValueError("Error: Unknown file format to load the finetune encoder.")

        # Move encoder to the target device
        try:
            encoder = encoder.to(target_device)
        except Exception:
            # Non-module objects or other issues; ignore move if not applicable
            pass

        return encoder

    except FileNotFoundError:
        raise FileNotFoundError(f"Model file not found: {model_path}")
    except Exception as e:
        raise ValueError(
            f"Error: Could not load the finetune encoder. "
            f"Please check the file path and format. "
            f"Original error: {str(e)}"
        )

def resolve_model_path(raw_path: str) -> str:
    p = Path(raw_path)
    
    # 1) direct / expanded
    cand = p.expanduser()
    if cand.exists():
        return str(cand)

    # 2) Strip leading '/' if path is absolute but doesn't exist (repo-relative path)
    search_path = raw_path
    if raw_path.startswith('/'):
        search_path = raw_path.lstrip('/')

    # 3) Try relative to current working directory
    attempt = Path.cwd().joinpath(search_path)
    if attempt.exists():
        return str(attempt)

    # 4) Try from src/pcb_graph_ssl/ directory (common structure)
    attempt = Path.cwd().parent.joinpath('src', 'pcb_graph_ssl', search_path)
    if attempt.exists():
        return str(attempt)

    # 5) Try from src/ directory
    attempt = Path.cwd().parent.joinpath('src', search_path)
    if attempt.exists():
        return str(attempt)

    # 6) relative to this file's repository (try several parent levels)
    this_file = Path(__file__).resolve()
    for up in range(1, 6):
        base = this_file.parents[up]
        attempt = base.joinpath(search_path)
        if attempt.exists():
            return str(attempt)

    # 7) if path contains 'pcb_graph_ssl' prefix, try stripping leading components
    parts = search_path.split(os.path.sep)
    if 'pcb_graph_ssl' in parts:
        idx = parts.index('pcb_graph_ssl')
        stripped = os.path.sep.join(parts[idx + 1 :])
        for up in range(1, 6):
            base = this_file.parents[up]
            attempt = base.joinpath(stripped)
            if attempt.exists():
                return str(attempt)

    # Not found — return the original (so load_model will raise FileNotFoundError with its path)
    return raw_path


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