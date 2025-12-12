import torch
import argparse
from datetime import datetime
from typing import Callable
import os
from pathlib import Path

import torch_geometric.data as Data
from torch_geometric.loader import DataLoader
from pcb_graph_ssl.dataset import PCBDataset
from pcb_graph_ssl.pre_train_ssl.model_pre import Pre_train_SSL_Model
from pcb_graph_ssl.finetune.model_finetune import FinetuneModel
from pcb_graph_ssl.models import make_mlp_head
from pcb_graph_ssl.train_eval_function import train, test

from pcb_graph_ssl.utilits import seed_everything, load_model, save_model, resolve_model_path

 

parser = argparse.ArgumentParser(description="Fine-tuning with pre-trained GIN as encoder")
parser.add_argument('--dataset_name', type=str, default="ltspice_examples", choices=["kicad_github", "ltspice_demos" , "ltspice_examples"], help='Name of the dataset to use')
parser.add_argument('--pretrained_model_path', type=str, required=True, help='Path to the pre-trained encoder')
parser.add_argument('--epochs', type=int, default=255, help='training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--seeds', type=int, nargs='+', default=[862], help='seeds list for multiple runs')
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.25, help='Decay factor for learning rate decay')
args= parser.parse_args()





def train_test_initiate_finetune(dataset_name: str, pretrained_model_path : str,
                                lr: float = 0.01, batch_size: int = 32,
                                epochs: int = 255, seed: int = 862
          ) -> float:
    train_dataset = PCBDataset(name = dataset_name, split="train")
    test_dataset = PCBDataset(name = dataset_name, split="test")

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    resolved_pretrained_path = resolve_model_path(pretrained_model_path)
    print(f"Original path: {pretrained_model_path}")
    print(f"Resolved path: {resolved_pretrained_path}")
    print(f"Resolved path exists: {Path(resolved_pretrained_path).exists()}")
    if not Path(resolved_pretrained_path).exists():
        checked = [pretrained_model_path, resolved_pretrained_path]
        raise FileNotFoundError(
            f"Pretrained model not found. Checked paths: {checked}.\nPlease provide an absolute path or a path relative to the repository root."
        )

    encoder = load_model(model_path=resolved_pretrained_path)

    in_dim=sum(encoder.hidden_channels)
    hidden_dim=[encoder.hidden_channels[-1], train_dataset.num_classes]

    last_mlp = make_mlp_head(in_dim=in_dim,hidden_dims=hidden_dim)

    model = FinetuneModel(encoder=encoder, last_mlp=last_mlp)
    # print(model)
    # Device selection: prefer CUDA when available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Move model to selected device (GPU if available)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, 
        step_size=args.lr_decay_step_size,      # lr_decay_step_size
        gamma=args.lr_decay_factor          # lr_decay_factor
            )

    criterion = torch.nn.CrossEntropyLoss()

    now = datetime.now()
    output_file = f"finetune_saved/metrics/{dataset_name}_{seed}_{lr}_{args.lr_decay_factor}_{args.lr_decay_factor}.csv"
    with open(output_file, 'w') as f:
        f.write(pretrained_model_path + "\n")
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)

        for epoch in range(epochs):
            train_loss = train(train_dataloader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score = test(test_dataloader, model, criterion)
            scheduler.step()

            print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, '
                  f'Test Accuracy: {test_accuracy:.4f}, Test F1 Score: {test_f1_score:.4f}, '
                  f'Test Recall: {test_recall_score:.4f}, Test Precision: {test_precision_score:.4f}')
            
            output_line = (
                f'{epoch:03d},{train_loss:.4f},{test_loss:.4f},{test_accuracy:.4f},'
                f'{test_f1_score:.4f},{test_recall_score:.4f},{test_precision_score:.4f}')
            
            # 3. Write to the file
            f.write(output_line + '\n')
        model_description = f"{dataset_name}_finetuned_from_{Path(resolved_pretrained_path).stem}"
        save_model(model, 
                   model_path=f'finetune_saved/models/{seed}_{dataset_name}_{epoch}_{Path(resolved_pretrained_path).stem}.pt',
                   weights_path=f'finetune_saved/weights/{seed}_{dataset_name}_{epoch}_{Path(resolved_pretrained_path).stem}.pt',
                   description=model_description)
    print(f"***** Training finished for {dataset_name}. Results saved to {output_file} *****") 

if __name__ == '__main__':
    for seed in args.seeds:
        print(f"Training with seed: {seed}")
        seed_everything(seed)
        train_test_initiate_finetune(dataset_name=args.dataset_name, pretrained_model_path=args.pretrained_model_path,
                                     lr=args.lr, batch_size=args.batch_size,
                                     epochs=args.epochs, seed=seed)
        