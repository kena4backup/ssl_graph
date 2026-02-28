import torch
import random
import numpy as np
import torch.nn.functional as F
from typing import Optional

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
