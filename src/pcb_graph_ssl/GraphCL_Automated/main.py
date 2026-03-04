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
parser.add_argument('--aug_ratio', type=float, default=0.3)
parser.add_argument('--gamma_joao', type=float, default=0.1)
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--seeds', type=int, nargs='+', default=[781, 236, 979, 618, 810], help='seeds list for multiple runs')


parser.add_argument('--num_layers', type=int, default=4, help='Number of GIN layers')
parser.add_argument('--hidden_channels', type=int, nargs='+', default=34, help='Number of hidden channels per GIN layer')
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

    train_dataset.set_aug_mode('sample')
    train_dataset.set_aug_ratio(aug_ratio)
    aug_prob = np.ones(25) / 25
    train_dataset.set_aug_prob(aug_prob)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    in_dim=train_dataset.num_features
    num_classes=train_dataset.num_classes
    encoder = SimpleGIN(in_channels=in_dim, hidden_channels=hidden_channels, num_layers=num_layers, num_classes=num_classes, last_mlp_layer=False)
    model = Pre_train_graphcl_auto(encoder)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)


    file = f'saved/{dataset_name}'
    path = Path(file)
    path.mkdir(parents=True, exist_ok=True)

    # Create the directory
    # parents=True: creates missing parent folders (like 'data' and 'reports')
    # exist_ok=True: does nothing if the folder already exists (prevents errors)
    output_file = path / f'{current_time}_{seed}_{aug_ratio}_{epochs}_{batch_size}_{lr}_sample_{gamma_joao}_metrics.csv'

    with open(output_file, 'w') as f:
        f.write('epoch,pretrain_loss,aug_prob\n')
        for epoch in range(1, epochs + 1):
            pretrain_loss, aug_prob = train(train_dataloader, model, optimizer, criterion_fn, gamma_joao, device)
            train_dataloader.dataset.set_aug_prob(aug_prob)

            formatted_prob = [f"{val:.3f}" for val in aug_prob]
            f.write(f"{epoch},{pretrain_loss:.4f},{'|'.join(formatted_prob)}\n")
            print(f"Epoch: {epoch:03d}, Pre-train Loss: {pretrain_loss:.4f}, Aug Prob: {formatted_prob}")


        save_model(model.get_encoder(), 
                model_path=  path / f'{current_time}_{seed}_{aug_ratio}_{epochs}_{batch_size}_{lr}_sample_{gamma_joao}_encoderModel.pt')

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
# ./run_cpu.sh main.py cpu-epyc-2 --dataset_name ltspice_examples --epochs 255 
# ./run_cpu.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --epochs 255
# ./run_cpu.sh main.py cpu-epyc-2 --dataset_name kicad_github --epochs 255
