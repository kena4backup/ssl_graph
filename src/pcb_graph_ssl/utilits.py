import torch
import random
import numpy as np
import torch.nn.functional as F
from typing import Optional
from pathlib import Path
import os

def drop_checker(loader1, loader2):
    ds1 = loader1.dataset
    ds2 = loader2.dataset
    
    type1 = getattr(ds1, 'aug_type', None)
    type2 = getattr(ds2, 'aug_type', None)

    # 1. Comparison Logic
    clean_loader = None
    aug_loader = None
    aug_mode = None

    if type1 is None and type2 is None:
        return {"status": "BOTH_ORIGINAL", "avg_drop_rate": 0.0}
    elif type1 is not None and type2 is not None:
        return {"status": "BOTH_AUGMENTED", "avg_drop_rate": 0.0}
    elif type1 is None:
        clean_loader = loader1
        aug_loader = loader2
        aug_mode = type2
    else:
        clean_loader = loader2
        aug_loader = loader1
        aug_mode = type1

    print(f"--- Comparing Clean vs {aug_mode} ---")

    # 2. Collect Statistics
    drop_rates = []

    for i, (b_clean, b_aug) in enumerate(zip(clean_loader, aug_loader)):
        
        current_drop = 0.0
        
        # Check Nodes
        if aug_mode == 'drop_nodes':
            diff = b_clean.num_nodes - b_aug.num_nodes
            current_drop = diff / b_clean.num_nodes
            print(f"Batch {i}: Nodes {b_clean.num_nodes} -> {b_aug.num_nodes} (Dropped {current_drop:.1%})")

        # Check Edges
        elif aug_mode == 'drop_edges':
            diff = b_clean.num_edges - b_aug.num_edges
            current_drop = diff / b_clean.num_edges
            print(f"Batch {i}: Edges {b_clean.num_edges} -> {b_aug.num_edges} (Dropped {current_drop:.1%})")

        drop_rates.append(current_drop)

        # Check first 5 batches only
        if i >= 4:
            break

    # 3. Calculate Average
    avg_rate = sum(drop_rates) / len(drop_rates) if drop_rates else 0.0
    
    # 4. RETURN the data
    return {
        "status": "SUCCESS",
        "aug_type": aug_mode,
        "avg_drop_rate": avg_rate,
        "batches_checked": len(drop_rates)
    }

def criterion_fn(z_1, z_2, temperature=0.5):
    '''
    Docstring for criterion_fn

    :param z_1: Embeddings from the original graphs
    :param z_2: Embeddings from the augmented graphs
    :return: Contrastive loss value
    '''
    batch_size, _ = z_1.size()
    device = z_1.device

    z_1 = F.normalize(z_1, dim=1)
    z_2 = F.normalize(z_2, dim=1)

    representations = torch.cat([z_1, z_2], dim=0)
    similarity_matrix = torch.matmul(representations, representations.T)

    sim_ij = torch.diag(similarity_matrix, batch_size)
    sim_ji = torch.diag(similarity_matrix, -batch_size)

    positives = torch.cat([sim_ij, sim_ji], dim=0)

    # Create mask on the correct device
    mask = (~torch.eye(2 * batch_size, 2 * batch_size, dtype=bool)).to(device)
    negatives = similarity_matrix * mask
    negatives[~mask.bool()]=-torch.inf

    logits = torch.cat([positives.unsqueeze(1), negatives], dim=1)
    labels = torch.zeros(2 * batch_size, dtype=torch.long, device=device)

    loss = F.cross_entropy(logits / temperature, labels)
    return loss



def nt_xent_loss(z1, z2, temperature=0.5):
    """
    Calculates NT-Xent (SimCLR) loss.
    z1, z2: Projected features of shape [Batch_Size, Dim]
    """
    device = z1.device
    batch_size = z1.shape[0]

    # 1. Normalize
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    # 2. Similarity Matrix
    representations = torch.cat([z1, z2], dim=0)
    similarity_matrix = torch.matmul(representations, representations.T)

    # 3. Extract Positives (Diagonals with offset)
    sim_ij = torch.diag(similarity_matrix, batch_size)
    sim_ji = torch.diag(similarity_matrix, -batch_size)
    positives = torch.cat([sim_ij, sim_ji], dim=0)

    # 4. Extract Negatives (Mask out self-comparisons)
    mask = (~torch.eye(2 * batch_size, 2 * batch_size, dtype=bool)).to(device)
    negatives = similarity_matrix[mask].view(2 * batch_size, -1)

    # 5. Logits (Positives are always column 0)
    logits = torch.cat([positives.unsqueeze(1), negatives], dim=1)
    
    # 6. Loss (Labels are all 0 because positives are in col 0)
    labels = torch.zeros(2 * batch_size, dtype=torch.long, device=device)
    
    return F.cross_entropy(logits / temperature, labels)




# z_1 = torch.tensor([
#     [1.0, 0.0, 0.0, 0.3],
#     [0.0, 3.0, 4.0, 0.0]
# ])

# # z_2:
# # Just simple numbers to allow code to run
# z_2 = torch.tensor([
#     [2.0, 2.0, 2.0, 0.6],
#     [5.0, 0.0, 0.0, 0.2]
# ])

# print("Contrastive Loss:", criterion_fn(z_1, z_2).item())
# print("NT-Xent Loss:", nt_xent_loss(z_1, z_2).item())
# # Both are same
# # Contrastive Loss: 1.8860294818878174
# # NT-Xent Loss: 1.8860294818878174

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




def save_model(model: torch.nn.Module, model_path: str, weights_path: Optional[str] = None, description: str = None) -> None:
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