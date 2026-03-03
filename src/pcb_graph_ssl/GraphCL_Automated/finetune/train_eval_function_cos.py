import torch
from torch.nn import Module
from typing import Callable
from torch_geometric.loader import DataLoader

from sklearn.metrics import precision_score, recall_score, f1_score


def train(train_loader: DataLoader, 
          model: Module, optimizer: torch.optim.Optimizer, criterion: Callable) -> tuple:
    '''
    Train the model for one epoch.

    :param train_loader: The iterator that yields batches of graphs for training
    :type train_loader: torch_geometric.loader.DataLoader
    :return: (train_loss, train_accuracy, train_f1_score)
    '''
    model.train()
    loss_total = 0
    correct = 0
    y_true_all = []
    y_pred_all = []
    print("=====" * 8)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    for data, _, _ in train_loader:
        optimizer.zero_grad()
        data = data.to(device)
        out = model(data)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * data.num_graphs

        with torch.no_grad():
            y_pred = out.argmax(dim=1)
            correct += (y_pred == data.y).sum().item()
            y_true_all.append(data.y.detach().cpu())
            y_pred_all.append(y_pred.detach().cpu())

    n = len(train_loader.dataset)
    train_loss = loss_total / n
    train_accuracy = correct / n

    y_true = torch.cat(y_true_all, dim=0).numpy()
    y_pred = torch.cat(y_pred_all, dim=0).numpy()
    train_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    return train_loss, train_accuracy, train_f1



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

    return test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score