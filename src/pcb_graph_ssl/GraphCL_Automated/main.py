from pathlib import Path
import torch
import numpy as np
from typing import Callable
from pcb_graph_ssl.GraphCL_Automated.dataset import PCBDataset, DataLoader
from pcb_graph_ssl.GraphCL_Automated.utilits import criterion_fn, seed_everything, save_model
from pcb_graph_ssl.GraphCL_Automated.train_with_joao_update import train
from pcb_graph_ssl.GraphCL_Automated.models import Pre_train_graphcl_auto, SimpleGIN
import argparse
from datetime import datetime

parser= argparse.ArgumentParser(description="Pre-training with GraphCL Automated")
parser.add_argument('--dataset_name', type=str, default="ltspice_examples", choices=["kicad_github", "ltspice_demos" , "ltspice_examples"], help='Name of the dataset to use')
parser.add_argument('--epochs', type=int, default=255, help='training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size')
parser.add_argument('--aug_mode', type=str, default="sample")
parser.add_argument('--aug_ratio', type=float, default=0.2)
parser.add_argument('--gamma_joao', type=float, default=0.1)
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--seeds', type=int, nargs='+', default=[781, 236, 979, 618, 810], help='seeds list for multiple runs')


parser.add_argument('--num_layers', type=int, default=4, help='Number of GIN layers')
parser.add_argument('--hidden_channels', type=int, nargs='+', default=34, help='Number of hidden channels per GIN layer')
parser.add_argument('--pretrain_10_percent', action='store_true', 
                    help='If set, pre-trains on only 10 percent of the training data (default: False)')
parser.add_argument('--early_stopping', action='store_true', help='Enable early stopping based on pre-training loss')
parser.add_argument('--patience', type=int, default=20, help='Early stopping patience: epochs with no loss improvement before stopping')
parser.add_argument('--min_epochs', type=int, default=10, help='Minimum number of epochs before early stopping can trigger')
# parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
# parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')

args= parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")

def train_initiate_pre(dataset_name: str, hidden_channels: int, num_layers: int, criterion_fn: Callable, aug_ratio: float, batch_size: int, epochs: int,
                        gamma_joao: float , lr: float,seed: int, device: torch.device) -> None:


    train_dataset =PCBDataset(name=dataset_name, split="train")
    in_dim=train_dataset.num_features
    num_classes=train_dataset.num_classes

    if args.pretrain_10_percent:
        pretrain_data , _ = train_dataset.get_split_subsets(pretrain_ratio=0.9)
    else:
        pretrain_data = train_dataset
 

    train_dataset.set_aug_mode('sample')
    train_dataset.set_aug_ratio(aug_ratio)
    aug_prob = np.ones(25) / 25
    train_dataset.set_aug_prob(aug_prob)

    train_dataloader = DataLoader(pretrain_data, batch_size=batch_size, shuffle=True)
    encoder = SimpleGIN(in_channels=in_dim, hidden_channels=hidden_channels, num_layers=num_layers, num_classes=num_classes, last_mlp_layer=False)
    model = Pre_train_graphcl_auto(encoder)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if args.pretrain_10_percent:
        file = f'saved10Percentlog/{dataset_name}'
    else:  
        file = f'savedlog/{dataset_name}'
        
    path = Path(file)
    path.mkdir(parents=True, exist_ok=True)

    # Create the directory
    # parents=True: creates missing parent folders (like 'data' and 'reports')
    # exist_ok=True: does nothing if the folder already exists (prevents errors)
    output_file = path / f'{current_time}_{seed}_{aug_ratio}_{epochs}_{batch_size}_{lr}_sample_{gamma_joao}_metrics.csv'

    best_loss = float('inf')
    epochs_without_improvement = 0
    stopped_epoch = None

    with open(output_file, 'w') as f:
        f.write('epoch,pretrain_loss,aug_prob\n')
        for epoch in range(1, epochs + 1):
            pretrain_loss, aug_prob = train(train_dataloader, model, optimizer, criterion_fn, gamma_joao, device)
            
            # if args.pretrain_10_percent:
            if isinstance(train_dataloader.dataset, torch.utils.data.Subset):
                train_dataloader.dataset.dataset.set_aug_prob(aug_prob)
            else:
                train_dataloader.dataset.set_aug_prob(aug_prob)

            formatted_prob = [f"{val:.3f}" for val in aug_prob]
            f.write(f"{epoch},{pretrain_loss:.4f},{'|'.join(formatted_prob)}\n")
            print(f"Epoch: {epoch:03d}, Pre-train Loss: {pretrain_loss:.4f}, Aug Prob: {formatted_prob}")

            # Early stopping check on pre-training loss
            if pretrain_loss < best_loss:
                best_loss = pretrain_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if args.early_stopping and epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
                stopped_epoch = epoch
                print(f'Early stopping triggered at epoch {epoch} '
                      f'(no loss improvement for {args.patience} epochs, best loss: {best_loss:.4f})')
                break

        actual_epochs = stopped_epoch if stopped_epoch is not None else epochs
        print(f'Pre-training finished after {actual_epochs}/{epochs} epochs.')

        save_model(model.get_encoder(), 
                model_path=  path / f'{current_time}_{seed}_{aug_ratio}_{actual_epochs}_{batch_size}_{lr}_sample_{gamma_joao}_encoderModel.pt')

if __name__ == "__main__":
    for seed in args.seeds:
        seed_everything(seed)
        train_initiate_pre(dataset_name=args.dataset_name,
                           hidden_channels=args.hidden_channels,
                           num_layers=args.num_layers,
                           criterion_fn=criterion_fn,
                           aug_ratio=args.aug_ratio,
                           batch_size=args.batch_size,
                           epochs=args.epochs,
                           gamma_joao=args.gamma_joao,
                           lr=args.lr,
                           seed=seed,
                           device=device
                           )
# ./run_cpu.sh main.py cpu-epyc-2 --dataset_name ltspice_examples
# ./run_cpu.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --epochs 350
# ./run_cpu.sh main.py cpu-epyc-2 --dataset_name kicad_github --epochs 500 


# ./run_graphclauto10.sh cpu-epyc-2 ltspice_demos 200 0.1 0.2
# ./run_graphclauto10.sh cpu-epyc-2 kicad_github 200 0.1 0.2
# ./run_graphclauto10.sh cpu-epyc-2 ltspice_examples 200 0.1 0.2

# ./run_graphclauto10.sh cpu-epyc-2 ltspice_demos 200 0.1 0.4
# ./run_graphclauto10.sh cpu-epyc-2 kicad_github 200 0.1 0.4
# ./run_graphclauto10.sh cpu-epyc-2 ltspice_examples 200 0.1 0.4

# ./run_graphclauto10.sh cpu-epyc-2 ltspice_demos 50 0.1 0.5
# ./run_graphclauto10.sh cpu-epyc-2 kicad_github 50 0.1 0.5
# ./run_graphclauto10.sh cpu-epyc-2 ltspice_examples 200 0.1 0.5


# ./run_graphclauto10.sh cpu-epyc-2 ltspice_demos 200 0.1 0.2 --early_stopping --patience 20
