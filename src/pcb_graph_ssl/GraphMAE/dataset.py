import os
import pickle
import torch
import numpy as np

from torch_geometric.data import InMemoryDataset,Data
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
        root: str = None,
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
        self.aug_type = aug_type
        self.aug_ratio = aug_ratio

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
    def get_split_subsets(self, train_ratio=0.9, seed=42):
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
        
        split_idx = int(len(self) * train_ratio)
        pretrain_indices = indices[:split_idx]
        finetune_indices = indices[split_idx:]
        
        return Subset(self, pretrain_indices), Subset(self, finetune_indices)
     

    def get(self, idx):
        data = super().get(idx)
        return data
