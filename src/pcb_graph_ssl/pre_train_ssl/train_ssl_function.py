import warnings
import torch
from typing import Callable
from torch_geometric.loader import DataLoader

def train_ssl(model: torch.nn.Module, train_loader : DataLoader, train_loader_aug1 : DataLoader,
              optimizer: torch.optim.Optimizer, criterion: Callable) -> float:
    '''
    train_loader: The iterator that yields batches of graphs for training
     train_loader_aug1: The iterator that yields batches of augmented graphs for training
    '''
    model.train()
    # Use the device where the model's parameters live (handles CPU/GPU)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    loss_total = 0
    print("====="*8)
    for batch, batch_aug1 in zip(train_loader,train_loader_aug1):
        optimizer.zero_grad()
        batch = batch.to(device)
        batch_aug1 = batch_aug1.to(device)

        out = model(batch)
        out_aug1 = model(batch_aug1)
        loss = criterion(out, out_aug1)
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * batch.num_graphs
        if batch.num_graphs != batch_aug1.num_graphs:
            warnings.warn("Batch size mismatch between original and augmented data loaders.")
    train_loss = loss_total / (len(train_loader.dataset))
    return train_loss