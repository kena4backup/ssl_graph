import os
import pickle
import torch
import numpy as np
from itertools import repeat

from torch_geometric.data import InMemoryDataset, Data, Batch
from torch_geometric.utils import from_networkx, subgraph
from typing import List, Optional, Callable

DATA_PATH = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..', 'data', 'circuit_completion'
)

class PCBDataset(InMemoryDataset):
    """PCB graph classification dataset based on
    https://github.com/Anwar-Said/Circuit-Completion-Using-GNNs/
    """

    circuit_datasets = ["kicad_github", "ltspice_demos", "ltspice_examples"]

    def __init__(
        self,
        name: str,
        split: str = "train",
        root: Optional[str] = None,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        force_reload: bool = False,
        aug_type: Optional[str] = None,
        aug_ratio: Optional[float] = None
    ):
        assert name in self.circuit_datasets
        self.name = name
        assert split in ["train", "test"]
        self.split = split
        if root is None:
            root = DATA_PATH
        super().__init__(root, transform, pre_transform, force_reload=force_reload)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        
        self.set_aug_mode('none')
        self.set_aug_ratio(0.2)
        self.set_aug_prob(np.ones(25)/25)
        self.augmentations = [drop_nodes, sub_graph, permute_edges, mask_nodes, lambda x,y:x]

    @property
    def raw_file_names(self) -> List[str]:
        return []

    @property
    def processed_file_names(self) -> List[str]:
        return [f"{self.name}_{self.split}.pt"]
    
    @property
    def processed_paths(self) -> List[str]:
        return [os.path.join(self.processed_dir, f) for f in self.processed_file_names]

    def download(self):
        pass # No download required

    def process(self):
        for name in self.circuit_datasets:

            with open(os.path.join(self.raw_dir, name) +  "_GC.pkl", "rb") as f:
                data = pickle.load(f)

            train_x, train_y = data["train_x"], data["train_y"]
            test_x, test_y = data["test_x"], data["test_y"]

            with open(os.path.join(self.raw_dir, name) + "_label_mapping.pkl", "rb") as f:
                mapping = pickle.load(f)

            # Transform to torch geometric
            pyg_train = []
            for graph, label in zip(train_x, train_y):
                pygraph = from_networkx(graph)
                types = [mapping.get(node_type) for node_type in pygraph.type]
                x = torch.zeros((pygraph.num_nodes, 5), dtype=torch.float32)
                for i, t in enumerate(types):
                    if not(t is None):
                        x[i, t] = 1.0
                y = torch.tensor([label], dtype=torch.long)
                pygraph.x = x
                pygraph.y = y
                del pygraph.type
                pyg_train.append(pygraph)
            
            # Save the splits
            torch.save(
                self.collate(pyg_train),
                os.path.join(self.processed_dir, f"{name}_train.pt")
            )

            pyg_test = []
            for graph, label in zip(test_x, test_y):
                pygraph = from_networkx(graph)
                types = [mapping.get(node_type) for node_type in pygraph.type]
                x = torch.zeros((pygraph.num_nodes, 5), dtype=torch.float32)
                for i, t in enumerate(types):
                    if not(t is None):
                        x[i, t] = 1.0
                y = torch.tensor([label], dtype=torch.long)
                pygraph.x = x
                pygraph.y = y
                del pygraph.type
                pyg_test.append(pygraph)
            
            # Save the splits
            torch.save(
                self.collate(pyg_test),
                os.path.join(self.processed_dir, f"{name}_test.pt")
            )

    def get_split_subsets(self, pretrain_ratio=0.9, seed=42):
        """
        Splits the current dataset into two Subsets.
        Default: 90% for unlabeled pre-training, 10% for labeled fine-tuning.
        """
        import numpy as np
        from torch.utils.data import Subset
        
        # Ensure reproducibility across main.py and main_finetune.py
        rng = np.random.default_rng(seed)
        indices = np.arange(len(self))
        rng.shuffle(indices)
        
        split_idx = int(len(self) * pretrain_ratio)
        pretrain_indices = indices[:split_idx]
        finetune_indices = indices[split_idx:]
        
        return Subset(self, pretrain_indices), Subset(self, finetune_indices)
     

    def set_aug_mode(self, aug_mode='none'):
        self.aug_mode = aug_mode

    def set_aug_ratio(self, aug_ratio=0.2):
        self.aug_ratio = aug_ratio

    def set_aug_prob(self, prob):
        if prob.ndim == 2:
            prob = prob.reshape(-1)
        self.aug_prob = prob



    def get(self, idx):
        # data, data1, data2 = self.data.__class__(), self.data.__class__(), self.data.__class__()
        # if hasattr(self.data, '__num_nodes__'):
        #     data.num_nodes, data1.num_nodes, data2.num_nodes = self.data.__num_nodes__[idx], self.data.__num_nodes__[idx], self.data.__num_nodes__[idx]
        # for key in self.data.keys():
        #     item, slices = self.data[key], self.slices[key]
        #     if torch.is_tensor(item):
        #         s = list(repeat(slice(None), item.dim()))
        #         s[self.data.__cat_dim__(key,
        #                                 item)] = slice(slices[idx],
        #                                                slices[idx + 1])
        #     else:
        #         s = slice(slices[idx], slices[idx + 1])
        #     data[key], data1[key], data2[key] = item[s], item[s], item[s]

        data = super().get(idx).clone()
        data1 = data.clone()
        data2 = data.clone()


        # pre-defined augmentations
        if self.aug_mode == 'none':
            n_aug1, n_aug2 = 4, 4
            data1 = self.augmentations[n_aug1](data1, self.aug_ratio)
            data2 = self.augmentations[n_aug2](data2, self.aug_ratio)
        elif self.aug_mode == 'uniform':
            n_aug = np.random.choice(25, 1)[0]
            n_aug1, n_aug2 = n_aug//5, n_aug%5
            data1 = self.augmentations[n_aug1](data1, self.aug_ratio)
            data2 = self.augmentations[n_aug2](data2, self.aug_ratio)
        elif self.aug_mode == 'sample':
            n_aug = np.random.choice(25, 1, p=self.aug_prob)[0]
            n_aug1, n_aug2 = n_aug//5, n_aug%5
            data1 = self.augmentations[n_aug1](data1, self.aug_ratio)
            data2 = self.augmentations[n_aug2](data2, self.aug_ratio)

        return data, data1, data2



def permute_edges(data, aug_ratio):

    node_num, _ = data.x.size()
    _, edge_num = data.edge_index.size()
    permute_num = int(edge_num * aug_ratio)

    edge_index = data.edge_index.numpy()

    idx_add = np.random.choice(node_num, (2, permute_num))

    # idx_add = [[idx_add[0, n], idx_add[1, n]] for n in range(permute_num) if not (idx_add[0, n], idx_add[1, n]) in edge_index]
    # edge_index = [edge_index[n] for n in range(edge_num) if not n in np.random.choice(edge_num, permute_num, replace=False)] + idx_add

    edge_index = np.concatenate((edge_index[:, np.random.choice(edge_num, (edge_num - permute_num), replace=False)], idx_add), axis=1)
    data.edge_index = torch.tensor(edge_index)

    return data

def sub_graph(data, aug_ratio):

    node_num, _ = data.x.size()
    _, edge_num = data.edge_index.size()
    sub_num = int(node_num * aug_ratio)

    edge_index = data.edge_index.numpy()

    idx_sub = [np.random.randint(node_num, size=1)[0]]
    idx_neigh = set([n for n in edge_index[1][edge_index[0]==idx_sub[0]]])

    count = 0
    while len(idx_sub) <= sub_num:
        count = count + 1
        if count > node_num:
            break
        if len(idx_neigh) == 0:
            break
        sample_node = np.random.choice(list(idx_neigh))
        if sample_node in idx_sub:
            continue
        idx_sub.append(sample_node)
        idx_neigh.union(set([n for n in edge_index[1][edge_index[0]==idx_sub[-1]]]))

    idx_drop = [n for n in range(node_num) if not n in idx_sub]
    idx_nondrop = idx_sub
    data.x = data.x[idx_nondrop]
    idx_dict = {idx_nondrop[n]:n for n in list(range(len(idx_nondrop)))}

    edge_index = data.edge_index.numpy()
    adj = torch.zeros((node_num, node_num))
    adj[edge_index[0], edge_index[1]] = 1
    adj[list(range(node_num)), list(range(node_num))] = 1
    adj = adj[idx_nondrop, :][:, idx_nondrop]
    edge_index = adj.nonzero().t()

    # edge_index = [[idx_dict[edge_index[0, n]], idx_dict[edge_index[1, n]]] for n in range(edge_num) if (not edge_index[0, n] in idx_drop) and (not edge_index[1, n] in idx_drop)] + [[n, n] for n in idx_nondrop]
    data.edge_index = edge_index
    # print(f"Subgraph: from {node_num} nodes to {len(idx_nondrop)} OR {data.x.shape} nodes.")
    # print(f"Subgraph: from {edge_num} edges to {data.edge_index.shape} edges.")

    if data.x.shape[0] < edge_index.max() :
        raise ValueError(f"Error in subgraph augmentation. data.x.shape[0] {data.x.shape[0]} != edge_index.max(){edge_index.max()}")
    
    data.num_nodes = len(idx_nondrop)
    return data

    
def drop_nodes(data, aug_ratio):

    node_num, _ = data.x.size()
    _, edge_num = data.edge_index.size()
    drop_num = int(node_num  * aug_ratio)

    idx_perm = np.random.permutation(node_num)

    idx_drop = idx_perm[:drop_num]
    idx_nondrop = idx_perm[drop_num:]
    idx_nondrop.sort()
    idx_dict = {idx_nondrop[n]:n for n in list(range(idx_nondrop.shape[0]))}

    edge_index = data.edge_index.numpy()
    adj = torch.zeros((node_num, node_num))
    adj[edge_index[0], edge_index[1]] = 1
    adj = adj[idx_nondrop, :][:, idx_nondrop]
    edge_index = adj.nonzero().t()
    
    try:
        data.edge_index = edge_index
        data.x = data.x[idx_nondrop]
    except:
        data = data
        raise ValueError("Error in dropping nodes.")

    # if data.x.shape[0] < edge_index.max():
    #     raise ValueError(f"Error in subgraph augmentation. data.x.shape[0] {data.x.shape[0]} != edge_index.max() {edge_index.max()}")

    data.num_nodes = len(idx_nondrop)

    return data

def mask_nodes(data, aug_ratio):

    node_num, feat_dim = data.x.size()
    mask_num = int(node_num * aug_ratio)

    token = data.x.mean(dim=0)
    idx_mask = np.random.choice(node_num, mask_num, replace=False)
    data.x[idx_mask] = torch.tensor(token, dtype=torch.float32)

    return data

def custom_collate(data_list):
    batch = Batch.from_data_list([d[0] for d in data_list])
    batch_1 = Batch.from_data_list([d[1] for d in data_list])
    batch_2 = Batch.from_data_list([d[2] for d in data_list])
    return batch, batch_1, batch_2


class DataLoader(torch.utils.data.DataLoader):
    def __init__(self, dataset, batch_size=1, shuffle=True,
                 **kwargs):
        super(DataLoader, self).__init__(dataset, batch_size, shuffle, collate_fn=custom_collate, **kwargs)


def drop_edges_mine(data: Data, aug_ratio: float) -> Data:
    '''
    Drop edges from a graph with probability aug_ratio.
    '''

    # Make a copy to avoid modifying the original
    num_edges = data.edge_index.size(1)
    
    # Edge case: no edges or single edge
    if num_edges <= 1:
        return data
    
    # Create mask for edges to keep (True = keep, False = drop)
    mask = torch.rand(num_edges) > aug_ratio
    
    # Ensure at least one edge is kept
    if mask.sum() == 0:
        # Keep at least one random edge
        keep_at_least = torch.randint(0, num_edges, (1,))
        mask[keep_at_least] = True
    
    # Get indices of edges to keep
    keep_idx = mask.nonzero(as_tuple=False).view(-1)
    
    # Filter edges
    data.edge_index = data.edge_index[:, keep_idx]
    
    # Filter edge attributes if they exist
    if hasattr(data, 'edge_attr') and data.edge_attr is not None:
        data.edge_attr = data.edge_attr[keep_idx]
    
    return data











def drop_nodes_mine(data: Data, aug_ratio: float) -> Data:
    '''
    Drop nodes from a graph with probability aug_ratio.
    Ensures at least one node is always kept.
    '''

    num_nodes = data.num_nodes
    
    if num_nodes <= 1:
        return data
    
    # Create mask for nodes to keep (True = keep, False = drop)
    mask = torch.rand(num_nodes) > aug_ratio
    
    # Ensure at least one node is kept
    if mask.sum() == 0:
        # Keep at least one random node
        keep_idx = torch.randint(0, num_nodes, (1,))
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        mask[keep_idx] = True
    
    # Get indices of nodes to keep
    keep_idx = mask.nonzero(as_tuple=False).view(-1)
    
    # Filter node features
    if hasattr(data, 'x') and data.x is not None:
        data.x = data.x[keep_idx]
    
    # Filter edges to only include those where both endpoints are kept
    # and relabel node indices
    data.edge_index, edge_mask = subgraph(
        subset=keep_idx,
        edge_index=data.edge_index,
        relabel_nodes=True,
        num_nodes=num_nodes
    )
    
    # Filter edge attributes if they exist
    if hasattr(data, 'edge_attr') and data.edge_attr is not None:
        data.edge_attr = data.edge_attr[edge_mask]
    
    # Update num_nodes
    data.num_nodes = len(keep_idx)
    
    return data
