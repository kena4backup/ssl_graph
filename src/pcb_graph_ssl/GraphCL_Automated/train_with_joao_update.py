
import torch
import numpy as np
from typing import Callable
from torch_geometric.loader import DataLoader

def train(train_loader: DataLoader, 
          model: torch.nn.Module , optimizer: torch.optim.Optimizer, criterion: Callable, gamma_joao : float , device : torch.device) -> float:
    '''
    Docstring for train

    :param train_loader: The iterator that yields batches of graphs for training
    :type train_loader: torch_geometric.loader.DataLoader
    '''
    model.train()
    loss_total = 0
    if isinstance(train_loader.dataset, torch.utils.data.Subset):
        aug_prob = train_loader.dataset.dataset.aug_prob
        tot = len(train_loader.dataset)
    else:
        aug_prob = train_loader.dataset.aug_prob
        tot = len(train_loader.dataset)

    
    # aug_prob = train_loader.dataset.aug_prob
    n_aug = np.random.choice(25, 1, p=aug_prob)[0]
    n_aug1, n_aug2 = n_aug//5, n_aug%5

    print("====="*8)
    for _, data1, data2 in train_loader:
        optimizer.zero_grad()
        # Move data batch to same device as model
        data1 = data1.to(device)
        data2 = data2.to(device)
        out1 = model(data1, n_aug1)
        out2 = model(data2, n_aug2)
        loss = criterion(out1, out2)
        loss.backward()
        optimizer.step()

        loss_total += loss.item() * data1.num_graphs
     
    # train_loss = loss_total / (len(train_loader.dataset))
    train_loss = loss_total / tot
    aug_prob = joao(train_loader, model, gamma_joao, criterion, device)
    return train_loss, aug_prob


def joao(loader, model, gamma_joao, criterion, device):
    if isinstance(loader.dataset, torch.utils.data.Subset):
        aug_prob = loader.dataset.dataset.aug_prob
    else:
        aug_prob = loader.dataset.aug_prob
    # aug_prob = loader.dataset.aug_prob


    # calculate augmentation loss
    loss_aug = np.zeros(25)


    for n in range(25):
        _aug_prob = np.zeros(25)
        _aug_prob[n] = 1

        if isinstance(loader.dataset, torch.utils.data.Subset):
            loader.dataset.dataset.set_aug_prob(_aug_prob)
            tot = len(loader.dataset)
            batch_size = loader.batch_size
        else:
            loader.dataset.set_aug_prob(_aug_prob)  
            tot = len(loader.dataset)  
            batch_size = loader.batch_size  
        # loader.dataset.set_aug_prob(_aug_prob) 

        n_aug1, n_aug2 = n//5, n%5

        count, count_stop = 0, tot//(batch_size *10)+1 # for efficiency, we only use around 10% of data to estimate the loss
        # count, count_stop = 0, len(loader.dataset)//(loader.batch_size*10)+1 # for efficiency, we only use around 10% of data to estimate the loss
        with torch.no_grad():
            for _, data1, data2 in loader:
                data1 = data1.to(device)
                data2 = data2.to(device)
                out1 = model(data1, n_aug1)
                out2 = model(data2, n_aug2)
                loss = criterion(out1, out2)
                loss_aug[n] += loss.item() * data1.num_graphs
                count += 1
                if count == count_stop:
                    break
        loss_aug[n] /= (count*batch_size )

    # view selection, projected gradient descent, reference: https://arxiv.org/abs/1906.03563
    beta = 1
    gamma = gamma_joao

    b = aug_prob + beta * (loss_aug - gamma * (aug_prob - 1/25))
    mu_min, mu_max = b.min()-1/25, b.max()-1/25
    mu = (mu_min + mu_max) / 2

    # bisection method
    while abs(np.maximum(b-mu, 0).sum() - 1) > 1e-2:
        if np.maximum(b-mu, 0).sum() > 1:
            mu_min = mu
        else:
            mu_max = mu
        mu = (mu_min + mu_max) / 2

    aug_prob = np.maximum(b-mu, 0)
    aug_prob /= aug_prob.sum()

    return aug_prob