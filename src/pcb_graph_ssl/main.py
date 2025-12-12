import torch
import random
import argparse
import numpy as np
import torch_geometric.data as Data
from torch.nn import Module
from typing import Callable
from datetime import datetime
from train_eval_function import train, test
from models import SimpleGIN

from torch_geometric.loader import DataLoader
from dataset import PCBDataset 

from utilits import seed_everything, save_model


# Device selection: prefer CUDA when available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


parser= argparse.ArgumentParser(description="Graph Classification with GIN")
parser.add_argument('--dataset_name', type=str, default="ltspice_examples", choices=["kicad_github", "ltspice_demos" , "ltspice_examples"], help='Name of the dataset to use')
parser.add_argument('--epochs', type=int, default=255, help='training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--num_layers', type=int, default=4, help='Number of GIN layers')
parser.add_argument('--hidden_channels', type=int, nargs='+', default=34, help='Number of hidden channels per GIN layer')
parser.add_argument('--seeds', type=int, nargs='+', default=[862, 5432, 7832, 67432, 323221 ], help='seeds list for multiple runs')
# [42, 453, 862, 7472, 2911]
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.25, help='Decay factor for learning rate decay')
args= parser.parse_args()


train_dataset =PCBDataset(name=  args.dataset_name, split="train")
test_dataset =PCBDataset(name=  args.dataset_name, split="test")

train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)

def train_test_initiate(train_loader: DataLoader,test_loader: DataLoader, epochs: int = 255, 
                        num_layers: int = 4, hidden_channels: int = 34
          ) -> float:
    # model.reset_parameters()
    in_dim=train_dataset.num_features
    num_classes=train_dataset.num_classes

    model = SimpleGIN(in_channels=in_dim, hidden_channels=hidden_channels, num_layers=num_layers, num_classes=num_classes)
    # Move model to selected device (GPU if available)
    model = model.to(device)
    # Print the Model Architecture
    # print("--- Model Architecture ---")
    # print(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, 
    step_size=args.lr_decay_step_size,      # lr_decay_step_size
    gamma=args.lr_decay_factor          # lr_decay_factor
        )

    now = datetime.now()
    output_file = f"training_saved/metrics/{args.dataset_name}_{seed}_{args.lr}_{args.epochs}.csv"

    # output_file = f"training_metric/training_results_{args.dataset_name}_{now.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(output_file, 'w') as f:
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)

        for epoch in range(epochs):
            train_loss = train(train_loader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score = test(test_loader, model, criterion)
            scheduler.step()

            print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, '
                  f'Test Accuracy: {test_accuracy:.4f}, Test F1 Score: {test_f1_score:.4f}, '
                  f'Test Recall: {test_recall_score:.4f}, Test Precision: {test_precision_score:.4f}')
            
            output_line = (
                f'{epoch:03d},{train_loss:.4f},{test_loss:.4f},{test_accuracy:.4f},'
                f'{test_f1_score:.4f},{test_recall_score:.4f},{test_precision_score:.4f}')
            

            # 3. Write to the file
            f.write(output_line + '\n')
            
        save_model(model, 
                   model_path=f'training_saved/models/{seed}_{args.dataset_name}_model_epoch_{epoch}.pt',
                   weights_path=f'training_saved/weights/{seed}_{args.dataset_name}_weights_epoch_{epoch}.pt')
    print(f"***** Training finished for {args.dataset_name}. Results saved to {output_file} *****") 



if __name__ == "__main__": 
    for seed in args.seeds:
        print(f"***** Starting training with seed {seed} *****")
        seed_everything(seed)
        train_test_initiate(train_loader=train_dataloader,test_loader=test_dataloader, epochs=args.epochs, num_layers=args.num_layers, hidden_channels=args.hidden_channels)


# ./run_cpu.sh main.py cpu-epyc-5 --dataset_name ltspice_examples --epochs 100 --seeds 862
# ./run_cpu.sh main.py cpu-epyc-5 --dataset_name ltspice_examples
# ./run_cpu.sh main.py cpu-epyc-5 --dataset_name ltspice_examples