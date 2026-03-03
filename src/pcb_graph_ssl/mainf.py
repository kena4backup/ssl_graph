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
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--num_layers', type=int, default=4, help='Number of GIN layers')
parser.add_argument('--hidden_channels', type=int, nargs='+', default=34, help='Number of hidden channels per GIN layer')
parser.add_argument('--seeds', type=int, nargs='+', default=[781, 236, 979, 618, 810], help='seeds list for multiple runs')
# [42, 453, 862, 7472, 2911] 
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
args= parser.parse_args()


train_dataset =PCBDataset(name=  args.dataset_name, split="train")
test_dataset =PCBDataset(name=  args.dataset_name, split="test")

train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)

now = datetime.now()
time=now.strftime("%Y%m%d_%H%M%S")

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

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


    import os
    from pathlib import Path
    output_file = f"training_savedfinal/metrics/{args.dataset_name}/{time}_{seed}_{args.lr}_{args.epochs}_{args.batch_size}_.csv"
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    # output_file = f"training_metric/training_results_{args.dataset_name}_{now.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(output_file, 'w') as f:
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)
        best_f1_score = 0.0
        best_f1_estimate = 0.0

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
            if test_f1_score > best_f1_score:
                best_f1_score = test_f1_score

            # 3. Write to the file
            f.write(output_line + '\n')

        model_path = f'training_savedfinal/models/{args.dataset_name}/{time}_{seed}__model_epoch_{epoch}_{args.batch_size}_.pt'
        weights_path = f'training_savedfinal/weights/{args.dataset_name}/{time}{seed}_{args.dataset_name}_weights_epoch_{epoch}_{args.batch_size}_.pt'
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        Path(weights_path).parent.mkdir(parents=True, exist_ok=True)
        save_model(model, model_path=model_path, weights_path=weights_path)
    print(f"***** Training finished for {args.dataset_name}. Results saved to {output_file} *****") 
    return test_f1_score, best_f1_score



if __name__ == "__main__": 
    test_f1=[]
    best_f1_scores = []
    for seed in args.seeds:
        print(f"***** Starting training with seed {seed} *****")  
        seed_everything(seed)
        test_f1_score, best_f1_score = train_test_initiate(train_loader=train_dataloader,test_loader=test_dataloader, epochs=args.epochs, num_layers=args.num_layers, hidden_channels=args.hidden_channels)
        test_f1.append(test_f1_score)
        best_f1_scores.append(best_f1_score)
    avg_f1 = np.mean(test_f1)
    avg_best_f1 = np.mean(best_f1_scores)
    std_f1 = np.std(test_f1, ddof=1) if len(test_f1) > 1 else 0.0
    std_best_f1 = np.std(best_f1_scores, ddof=1) if len(best_f1_scores) > 1 else 0.0

    print(f"***** Average Best Test F1 Score over seeds {args.seeds}: {avg_best_f1:.4f} *****")
    print(f"***** Average Test F1 Score over seeds {args.seeds}: {avg_f1:.4f} *****")
    print(f"***** Std Dev Best Test F1 Score: {std_best_f1:.4f} *****")
    print(f"***** Std Dev Test F1 Score: {std_f1:.4f} *****")

    file = f"training_savedfinal/metrics/avg_{args.dataset_name}_{seed}_{args.epochs}_{args.batch_size}.csv"
    with open(file, 'w') as f:
        header = "Seeds,Average Test F1 Score,Std Dev Test F1 Score,Average Best Test F1 Score,Std Dev Best Test F1 Score\n"
        f.write(header)
        output_line = f"{args.seeds},{avg_f1:.4f},{std_f1:.4f},{avg_best_f1:.4f},{std_best_f1:.4f}\n"
        f.write(output_line)

    # Experimental log with all args and results
    exp_log_file = f"training_savedfinal/metrics/experiment_log_{args.dataset_name}_{time}.txt"
    with open(exp_log_file, 'w') as log:
        log.write("===== Experiment Log =====\n")
        log.write(f"Date/Time: {now}\n")
        log.write(f"Dataset: {args.dataset_name}\n")
        log.write(f"Epochs: {args.epochs}\n")
        log.write(f"Batch Size: {args.batch_size}\n")
        log.write(f"Learning Rate: {args.lr}\n")
        log.write(f"Num Layers: {args.num_layers}\n")
        log.write(f"Hidden Channels: {args.hidden_channels}\n")
        log.write(f"Seeds: {args.seeds}\n")
        # log.write(f"LR Decay Step Size: {args.lr_decay_step_size}\n")
        # log.write(f"LR Decay Factor: {args.lr_decay_factor}\n")
        log.write("\n------------------------ Results ------------------------\n")
        log.write(f"Test F1 Scores: {test_f1}\n")
        log.write(f"Best Test F1 Scores: {best_f1_scores}\n")
        log.write(f"Average Test F1 Score: {avg_f1:.4f}\n")
        log.write(f"Std Dev Test F1 Score: {std_f1:.4f}\n")
        log.write(f"Average Best Test F1 Score: {avg_best_f1:.4f}\n")
        log.write(f"Std Dev Best Test F1 Score: {std_best_f1:.4f}\n")

# ./run_cpu_safe.sh mainf.py cpu-epyc-2 --dataset_name ltspice_demos --num_layers 4 --batch_size 128 --lr 0.001 --epochs 100 --hidden_channels 32 32 32 32
# ./run_cpu_safe.sh mainf.py cpu-epyc-2 --dataset_name kicad_github --num_layers 4 --batch_size 128 --lr 0.001 --epochs 100 --hidden_channels 32 32 32 32
# ./run_cpu_safe.sh mainf.py cpu-epyc-2 --dataset_name ltspice_examples --num_layers 4 --batch_size 128 --lr 0.001 --epochs 100 --hidden_channels 32 32 32 32
