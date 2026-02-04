import torch
import torch_geometric.data as Data
from torch.nn import Module
from typing import Callable
from datetime import datetime
from torch_geometric.loader import DataLoader


from sklearn.metrics import precision_score, recall_score, f1_score


def train(train_loader: DataLoader, 
          model: Module , optimizer: torch.optim.Optimizer, criterion: Callable ) -> float:
    '''
    Docstring for train

    :param train_loader: The iterator that yields batches of graphs for training
    :type train_loader: torch_geometric.loader.DataLoader
    '''
    model.train()
    loss_total = 0
    print("====="*8)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    for data,_ ,_ in train_loader:
        optimizer.zero_grad()
        # Move data batch to same device as model
        data = data.to(device)
        out = model(data)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * data.num_graphs
    train_loss = loss_total / (len(train_loader.dataset))
    return train_loss

@torch.no_grad()
def test(test_loader: DataLoader, model : Module , criterion: Callable ) -> float:
    '''
    Docstring for test
    :param test_loader: The iterator that yields batches of graphs for testing
    :type test_loader: torch_geometric.loader.DataLoader
    '''

    model.eval()
    correct=0
    loss=0
    num_classes=5

    y=[]
    pred=[]
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    f1_estimates = []

    for data,_ ,_ in test_loader:
        # Move data batch to same device as model
        data = data.to(device)
        out=model(data)
        y_pred=out.argmax(dim=1)
        correct += (y_pred==data.y).sum().item()
        loss += criterion(out, data.y).item() * data.num_graphs

        y_batch = torch.nn.functional.one_hot(data.y, num_classes = num_classes)
        pred_batch = torch.nn.functional.one_hot(y_pred, num_classes = num_classes)

        y.append(y_batch)
        pred.append(pred_batch)
        fl_1 = f1_score(data.y.cpu(), y_pred.cpu(), average='weighted',zero_division=0)
        f1_estimates.append(fl_1)

    test_loss = loss / len(test_loader.dataset)
    test_accuracy = correct / len(test_loader.dataset)

    y_total=torch.cat(y, dim=0)
    pred_total=torch.cat(pred, dim=0)
    test_f1_score = f1_score(y_total, pred_total, average='weighted',zero_division=0)
    test_recall_score = recall_score(y_total, pred_total, average='weighted',zero_division=0)
    test_precision_score = precision_score(y_total, pred_total, average='weighted',zero_division=0)

    return test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score , sum(f1_estimates) / len(f1_estimates)
