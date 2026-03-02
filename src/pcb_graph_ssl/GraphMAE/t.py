import torch
from torch_geometric.data import Data
from torch_geometric import nn
import numpy as np
from torch.nn import Module

nsrc = torch.tensor([0, 0, 1])
ndst = torch.tensor([1, 2, 3])

# Define total nodes (e.g., if you have 5 nodes, node 4 is isolated)
n_node = 5

# ng = dgl.graph((nsrc, ndst), num_nodes=n_node)

# print(ng)

# 1. Stack your source and destination into an edge_index
# DGL's (nsrc, ndst) becomes a 2xN tensor in PyG
edge_index = torch.stack([nsrc, ndst], dim=0)

# 2. Initialize the Data object
data = Data(edge_index=edge_index, num_nodes=n_node)
print(data)

# Output: Data(edge_index=[2, num_edges], num_nodes=n_node)
# Adding node features (x) and edge features (edge_attr)
data.x = torch.randn(n_node, 3)  # Example node features with 3 dimensions  

# data.edge_attr = torch.randn(edge_index.size(1), 2)  # Example edge features with 2 dimensions

# Output: Data(edge_index=[2, num_edges], num_nodes=n_node, x=[num_nodes, num_node_features], edge_attr=[num_edges, num_edge_features])

from torch_geometric.utils import remove_self_loops, add_self_loops

# This ensures a clean slate before adding loops
edge_index, _ = remove_self_loops(data.edge_index)
data.edge_index, _ = add_self_loops(edge_index, num_nodes=data.num_nodes)
# print(data.edge_index)
# tensor([[0, 0, 1, 0, 1, 2, 3, 4],
#         [1, 2, 3, 0, 1, 2, 3, 4]])

# print('Original Edge Index:\n', data.num_nodes())

# mask_rates = torch.FloatTensor(np.ones(data.edge_index.shape[1]) * 0.3)

# print('Mask Rates np',mask_rates)

# mask_rates = torch.full((data.edge_index.shape[1],), 0.5)


# print('Mask Rates full',mask_rates)

# masks = torch.bernoulli(1 - mask_rates)
# print('Mask ',masks)
# mask_idx = masks.nonzero()
# print(mask_idx)
# ______________________________________________________________________________________
# import torch

# n = 10
# # Generate a random permutation of integers from 0 to 9
# perm = torch.randperm(n)

# print(f"Original range: {torch.arange(n)}")
# print(f"Shuffled perm:  {perm}")

# # How you used it in your code:
# mask_rate = 0.3
# num_mask = int(mask_rate * n) # 3 nodes

# mask_idx = perm[:num_mask]    # Take the first 3 random numbers
# keep_idx = perm[num_mask:]    # Take the rest

# import torch

# n = 10
# # Generate a random permutation of integers from 0 to 9
# perm = torch.randperm(n)

# print(f"Original range: {torch.arange(n)}")
# print(f"Shuffled perm:  {perm}")

# # How you used it in your code:
# mask_rate = 0.3
# num_mask = int(mask_rate * n) # 3 nodes

# mask_idx = perm[:num_mask]    # Take the first 3 random numbers
# keep_idx = perm[num_mask:]    # Take the rest

# print(f"Indices to mask: {mask_idx}")
# print(f"Indices to keep: {keep_idx}")
# ______________________________________________________________________________________

# import torch
# import torch.nn as nn
# from torch_geometric.data import Data
# from copy import copy

class MaskTester(Module):
    def __init__(self, in_dim):
        super().__init__()
        self.in_dim = in_dim
        # SSL Parameters
        self._replace_rate = 0.1      # 10% of masked nodes become random noise
        self._mask_token_rate = 0.8   # 80% of masked nodes become the [MASK] token
        
        # The learnable token we discussed
        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim))
        # Initialize it with small values so it's not just zeros
        nn.init.xavier_normal_(self.enc_mask_token)

    def encoding_mask_noise(self, g, x, mask_rate=0.3):
        num_nodes = g.num_nodes
        perm = torch.randperm(num_nodes, device=x.device)
        num_mask_nodes = int(mask_rate * num_nodes)

        # random masking
        mask_nodes = perm[: num_mask_nodes]
        keep_nodes = perm[num_mask_nodes: ]

        out_x = g.x.clone()
        if -0.3 > 0:
            num_noise_nodes = int(self._replace_rate * num_mask_nodes)
            perm_mask = torch.randperm(num_mask_nodes, device=x.device)

            # Identify which masked nodes become [MASK] tokens and which become random noise
            token_nodes = mask_nodes[perm_mask[: int(self._mask_token_rate * num_mask_nodes)]]
            noise_nodes = mask_nodes[perm_mask[-int(self._replace_rate * num_mask_nodes):]]

            # Pick random features from other nodes to use as noise
            noise_to_be_chosen = torch.randperm(num_nodes, device=x.device)[:num_noise_nodes]


            out_x[token_nodes] = 0.0
            out_x[noise_nodes] = g.x[noise_to_be_chosen]
        else:
            token_nodes = mask_nodes
            out_x[mask_nodes] = 0.0

        out_x[token_nodes] += self.enc_mask_token

        use_g = g.clone()
        use_g.x = out_x

        return use_g, out_x, (mask_nodes, keep_nodes)

# # --- 1. Create Synthetic Data ---
# num_nodes = 10
# feat_dim = 4

# # Simple edge_index: 0->1, 1->2, ... 8->9
# edge_index = torch.stack([torch.arange(num_nodes-1), torch.arange(1, num_nodes)], dim=0)
# # Node features: 0, 1, 2, 3... (easy to see changes)
# x = torch.arange(num_nodes * feat_dim).view(num_nodes, feat_dim).float()

# data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)

# # --- 2. Run the Function ---
# tester = MaskTester(in_dim=feat_dim)
# masked_data, masked_x, (m_nodes, k_nodes) = tester.encoding_mask_noise(data, data.x, mask_rate=0.4)

# # --- 3. Inspect Results ---
# print(f"Original x[0]:\n{x[0]}")
# print(f"Masked nodes indices: {m_nodes.tolist()}")
# print(f"\nExample of a masked node (should match enc_mask_token):\n{masked_x[m_nodes[2]]}")
# print(f"Learnable Token Value:\n{tester.enc_mask_token.detach()}")


# _________________________________________________________________________________________


# import torch
# from torch_geometric.data import Data
# from torch_geometric.loader import DataLoader
# import torch.nn as nn

# # --- 1. Reuse your MaskTester Class ---

# # --- 2. Create a List of Synthetic Graphs ---
# def create_dummy_graph(num_nodes, feat_dim, label):
#     x = torch.ones((num_nodes, feat_dim)) * label  # Values = label to identify graph
#     edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long) # Simple loop
#     return Data(x=x, edge_index=edge_index, num_nodes=num_nodes, y=torch.tensor([label]))

# # Create 4 small graphs
# graph_list = [create_dummy_graph(num_nodes=3, feat_dim=4, label=i) for i in range(4)]

# # --- 3. Use DataLoader to Create a Batch ---
# loader = DataLoader(graph_list, batch_size=2, shuffle=False)

# # Get the first batch
# batch = next(iter(loader))

# print(f"Batch Object: {batch}")
# print(f"Nodes in this batch: {batch.num_nodes}") # Should be 3+3=6
# print(f"Batch vector: {batch.batch}") # [0,0,0, 1,1,1]

# # --- 4. Run Masking on the Batch ---
# tester = MaskTester(in_dim=4)
# masked_batch, masked_x, (m_nodes, k_nodes) = tester.encoding_mask_noise(batch, batch.x, mask_rate=0.5)

# print("\n--- Masking Results ---")
# print(f"Total nodes masked: {len(m_nodes)}")
# print(f"Masked node indices (across the whole batch): {m_nodes}")


# # 1. Get the graph ID for every masked node
# masked_node_graph_ids = batch.batch[m_nodes]

# # 2. Count how many masked nodes are in each graph
# unique_graphs, counts = torch.unique(masked_node_graph_ids, return_counts=True)

# for graph_id, count in zip(unique_graphs.tolist(), counts.tolist()):
#     print(f"Graph {graph_id} has {count} masked nodes")

# ______________________________________________________________________________________________

import numpy as np

# 1. Set the global state (this represents your seed_everything)
np.random.seed(99)
global_start = np.random.random()
print(f"Global Start Value: {global_start:.6f}")

# 2. Use a local generator for your 90/10 split
# This is what will happen inside your get_split_subsets
local_seed = 42
rng = np.random.default_rng(local_seed)

# Perform some "heavy" random operations locally
dummy_indices = np.arange(10)
rng.shuffle(dummy_indices) 
local_rand = rng.random()

print(f"--- Local RNG used (Shuffled: {dummy_indices}, Rand: {local_rand:.6f}) ---")

# 3. Check the global state again
# If the local generator was truly isolated, the "next" global value
# should be exactly what's expected from seed 99, 
# as if the local RNG never existed.
global_next = np.random.random()
print(f"Global Next Value:  {global_next:.6f}")

# VERIFICATION
np.random.seed(99)
_ = np.random.random() # skip the first one
expected_next = np.random.random()
print(f"Expected Next:     {expected_next:.6f}")

if global_next == expected_next:
    print("\nSUCCESS: The global seed state was NOT disturbed by the local RNG!")