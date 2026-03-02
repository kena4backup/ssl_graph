import torch
import random
import argparse
import numpy as np
import torch_geometric.data as Data
from torch.nn import Module
from typing import Callable
from datetime import datetime
from pcb_graph_ssl.train_eval_function import train, test
from pcb_graph_ssl.models import SimpleGIN

from torch_geometric.loader import DataLoader
from pcb_graph_ssl.dataset import PCBDataset 

from pcb_graph_ssl.utilits import seed_everything, save_model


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
parser.add_argument('--pretrain_10_percent', action='store_true', 
                    help='If set, pre-trains on only 10 percent of the training data (default: False)')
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
        # Create the 90/10 split
    if args.pretrain_10_percent:
        print("Pre-training on 90 percent of the training data...")
        pretrain_data , _ = train_dataset.get_split_subsets(train_ratio=0.9)
    else:
        pretrain_data = train_dataset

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


    output_file = f"training_saved/metrics/{args.dataset_name}_{seed}_{args.lr}_{args.epochs}_{args.batch_size}_{time}.csv"

    # output_file = f"training_metric/training_results_{args.dataset_name}_{now.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(output_file, 'w') as f:
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)
        best_f1_score = 0.0
        best_f1_estimate = 0.0

        for epoch in range(epochs):
            train_loss = train(train_loader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score, test_f1_estimate = test(test_loader, model, criterion)
            # scheduler.step()
            if epoch % args.lr_decay_step_size == 0:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = args.lr_decay_factor * param_group['lr']

            print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, '
                  f'Test Accuracy: {test_accuracy:.4f}, Test F1 Score: {test_f1_score:.4f}, '
                  f'Test Recall: {test_recall_score:.4f}, Test Precision: {test_precision_score:.4f}, Test F1 Estimate: {test_f1_estimate:.4f}')
            
            output_line = (
                f'{epoch:03d},{train_loss:.4f},{test_loss:.4f},{test_accuracy:.4f},'
                f'{test_f1_score:.4f},{test_recall_score:.4f},{test_precision_score:.4f},{test_f1_estimate:.4f}')
            if test_f1_score > best_f1_score:
                best_f1_score = test_f1_score
            if test_f1_estimate > best_f1_estimate:
                best_f1_estimate = test_f1_estimate
            

            # 3. Write to the file
            f.write(output_line + '\n')
            
        save_model(model, 
                   model_path=f'training_saved/models/{seed}_{args.dataset_name}_model_epoch_{epoch}_{args.batch_size}_{time}.pt',
                   weights_path=f'training_saved/weights/{seed}_{args.dataset_name}_weights_epoch_{epoch}_{args.batch_size}_{time}.pt')
    print(f"***** Training finished for {args.dataset_name}. Results saved to {output_file} *****") 
    return test_f1_score, test_f1_estimate, best_f1_score, best_f1_estimate



if __name__ == "__main__": 
    test_f1=[]
    test_f1_estimate=[]
    best_f1_scores = []
    best_f1_estimates = []
    for seed in args.seeds:
        print(f"***** Starting training with seed {seed} *****")  
        seed_everything(seed)
        test_f1_score, test_f1_est, best_f1_score, best_f1_est = train_test_initiate(train_loader=train_dataloader,test_loader=test_dataloader, epochs=args.epochs, num_layers=args.num_layers, hidden_channels=args.hidden_channels)
        test_f1.append(test_f1_score)
        test_f1_estimate.append(test_f1_est)
        best_f1_scores.append(best_f1_score)
        best_f1_estimates.append(best_f1_est)
    avg_f1= sum(test_f1)/len(test_f1)
    avg_f1_est= sum(test_f1_estimate)/len(test_f1_estimate)
    avg_best_f1= sum(best_f1_scores)/len(best_f1_scores)
    avg_best_f1_est= sum(best_f1_estimates)/len(best_f1_estimates)
    print(f"***** Average Best Test F1 Score over seeds {args.seeds}: {avg_best_f1:.4f} *****")
    print(f"***** Average Best Test F1 Estimate over seeds {args.seeds}: {avg_best_f1_est:.4f} *****")
    print(f"***** Average Test F1 Score over seeds {args.seeds}: {avg_f1:.4f} *****")
    print(f"***** Average Test F1 Estimate over seeds {args.seeds}: {avg_f1_est:.4f} *****")
    file = f"training_saved/metrics/avg_{args.dataset_name}_{seed}_{args.epochs}_{args.batch_size}.csv"
    with open(file, 'w') as f:
        header = "Seeds,Average Test F1 Score,Average Test F1 Estimate,Average Best Test F1 Score,Average Best Test F1 Estimate\n"
        f.write(header)
        output_line = f"{args.seeds},{avg_f1:.4f},{avg_f1_est:.4f},{avg_best_f1:.4f},{avg_best_f1_est:.4f}\n"
        f.write(output_line)
