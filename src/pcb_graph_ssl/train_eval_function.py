import torch
import torch_geometric.data as Data
from torch.nn import Module
from typing import Callable
from datetime import datetime


from sklearn.metrics import precision_score, recall_score, f1_score


def train(train_loader: Data.DataLoader, 
          model: Module , optimizer: torch.optim.Optimizer, criterion: Callable ) -> float:
    
    model.train()
    loss_total = 0
    print("====="*8)
    for data in train_loader:
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * data.num_graphs
    train_loss = loss_total / (len(train_loader.dataset))
    return train_loss

@torch.no_grad()
def test(test_loader: Data.DataLoader, model : Module , criterion: Callable ) -> float:
    model.eval()
    correct=0
    loss=0
    num_classes=5

    y=[]
    pred=[]
    for data in test_loader:
        out=model(data)
        y_pred=out.argmax(dim=1)
        correct += (y_pred==data.y).sum().item()
        loss += criterion(out, data.y).item() * data.num_graphs

        y_batch = torch.nn.functional.one_hot(data.y, num_classes = num_classes)
        pred_batch = torch.nn.functional.one_hot(y_pred, num_classes = num_classes)

        y.append(y_batch)
        pred.append(pred_batch)

    test_loss = loss / len(test_loader.dataset)
    test_accuracy = correct / len(test_loader.dataset)

    y_total=torch.cat(y, dim=0)
    pred_total=torch.cat(pred, dim=0)
    test_f1_score = f1_score(y_total, pred_total, average='weighted',zero_division=0)
    test_recall_score = recall_score(y_total, pred_total, average='weighted',zero_division=0)
    test_precision_score = precision_score(y_total, pred_total, average='weighted',zero_division=0)

    return test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score
