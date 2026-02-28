import torch
from pathlib import Path
import argparse
from datetime import datetime
from torch_geometric.loader import DataLoader

from pcb_graph_ssl.GraphCL.train_eval_function import train, test
from pcb_graph_ssl.GraphCL.models import SimpleGIN
from pcb_graph_ssl.GraphCL.dataset import PCBDataset 
from pcb_graph_ssl.GraphCL.utilits import seed_everything, save_model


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


Full_dataset =PCBDataset(name=  args.dataset_name, split="train")
test_dataset =PCBDataset(name=  args.dataset_name, split="test")

if args.pretrain_10_percent:
    _ , train_dataset = Full_dataset.get_split_subsets(pretrain_ratio=0.9)
else:
    train_dataset = Full_dataset

train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)

now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")

def train_test_initiate(train_loader: DataLoader,test_loader: DataLoader, epochs: int = 255, 
                        num_layers: int = 4, hidden_channels: int = 34, batch_size: int = 128, lr: float = 0.01, seed: int = 42
          ) -> float:
    # model.reset_parameters()

    if args.pretrain_10_percent:
        in_dim=train_dataset.dataset.num_features
        num_classes=train_dataset.dataset.num_classes
    else:
        in_dim=train_dataset.num_features
        num_classes=train_dataset.num_classes

    model = SimpleGIN(in_channels=in_dim, hidden_channels=hidden_channels, num_layers=num_layers, num_classes=num_classes)
    # Move model to selected device (GPU if available)
    model = model.to(device)
    # Print the Model Architecture
    # print("--- Model Architecture ---")
    # print(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs)
    
    if isinstance(train_loader.dataset, torch.utils.data.Subset):
        file = f'saved10Percent/{args.dataset_name}'
    else:
        file = f'saved/{args.dataset_name}'
    path = Path(file)
    path.mkdir(parents=True, exist_ok=True)


    output_file = path / f'{current_time}_{seed}_{epochs}_{batch_size}_{lr}_Baseline_metrics.csv'

    # output_file = f"training_metric/training_results_{args.dataset_name}_{now.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(output_file, 'w') as f:
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)
        best_f1_score = 0.0
        best_f1_estimate = 0.0

        for epoch in range(epochs):
            train_loss = train(train_loader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score, test_f1_estimate = test(test_loader, model, criterion)
            scheduler.step()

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
                model_path=  path / f'{current_time}_{seed}_{epochs}_{batch_size}_{num_layers}_{hidden_channels}_{lr}_baseline.pt')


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
        test_f1_score, test_f1_est, best_f1_score, best_f1_est = train_test_initiate(train_loader=train_dataloader,
                                                                                     test_loader=test_dataloader, 
                                                                                     epochs=args.epochs, num_layers=args.num_layers,
                                                                                     hidden_channels=args.hidden_channels,
                                                                                     batch_size=args.batch_size, lr=args.lr, seed=seed)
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

    if args.pretrain_10_percent:
        file = f"saved10Percent/{args.dataset_name}/{current_time}_avg_{args.epochs}_{args.batch_size}.txt"
    else:
        file = f"saved/{args.dataset_name}/{current_time}_avg_{args.epochs}_{args.batch_size}.txt"
    
    results_content = f"""
    {'='*60}
    {args.dataset_name} {'10% data' if args.pretrain_10_percent else ''}, layers={args.num_layers}, hidden_channels={args.hidden_channels}, batch_size={args.batch_size}, lr={args.lr}, epochs={args.epochs}
    RESULTS FOR SEEDS: {args.seeds}
    {'='*60}
    * Best Test F1:           {avg_best_f1:.4f}
    * Best Test F1 (Est):     {avg_best_f1_est:.4f}
    * Average Test F1:        {avg_f1:.4f}
    * Average Test F1 (Est):  {avg_f1_est:.4f}
    {'='*60}
    """
    # Save to file (mode 'a' appends so you don't overwrite previous runs)
    with open(file, "a") as f:
        f.write(results_content)

    print(f"Results saved to {file}")
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_examples --hidden_channels 12 --batch_size 32 --epochs 100  --pretrain_10_percent
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 12 --batch_size 32 --epochs 100  --pretrain_10_percent
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 12 --batch_size 32 --epochs 100  --pretrain_10_percent
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_examples --num_layers 8 --hidden_channels 32 --batch_size 32 --epochs 100 --pretrain_10_percent
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github  --num_layers 6 --hidden_channels 64 --batch_size 32 --epochs 100 --pretrain_10_percent
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos  --num_layers 6 --hidden_channels 64 --batch_size 32 --epochs 100 --pretrain_10_percent
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github  --num_layers 6 --hidden_channels 32 --batch_size 32 --epochs 200 --pretrain_10_percent
