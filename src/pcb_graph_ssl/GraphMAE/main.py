from pathlib import Path
import torch
import numpy as np
from pcb_graph_ssl.GraphMAE.dataset import PCBDataset
from pcb_graph_ssl.GraphMAE.utilits import seed_everything, save_model
from pcb_graph_ssl.GraphMAE.pre_model import PreModel
from pcb_graph_ssl.GraphMAE.train_with_graphmae import train
import argparse
from datetime import datetime

from torch_geometric.loader import DataLoader


parser= argparse.ArgumentParser(description="Pre-training with GraphMAE")
parser.add_argument('--dataset_name', type=str, default="ltspice_examples", choices=["kicad_github", "ltspice_demos" , "ltspice_examples"], help='Name of the dataset to use')
parser.add_argument('--epochs', type=int, default=255, help='training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size')

parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--seeds', type=int, nargs='+', default=[781, 236, 979, 618, 810], help='seeds list for multiple runs')


parser.add_argument('--num_layers', type=int, default=4, help='Number of GIN layers')
parser.add_argument('--hidden_channels', type=int, nargs='+', default=34, help='Number of hidden channels per GIN layer')
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
parser.add_argument('--feat_drop', type=float, default=0.01, help='Feature drop rate for the encoder')
parser.add_argument('--mask_rate', type=float, default=0.4, help='Masking rate for node features')
parser.add_argument('--decoder_type', type=str, default="gin", help='Type of decoder to use (e.g., "gin")')
parser.add_argument('--loss_fn', type=str, default="sce", help='Loss function to use (e.g., "sce")')
parser.add_argument('--drop_edge_rate', type=float, default=0.0, help='Rate of edge dropping for data augmentation')
parser.add_argument('--replace_rate', type=float, default=0.1, help='Rate of node feature replacement for data augmentation')
parser.add_argument('--alpha_l', type=float, default=2, help='Weighting factor for the loss function')
parser.add_argument('--pretrain_10_percent', action='store_true', 
                    help='If set, pre-trains on only 10 percent of the training data (default: False)')

args= parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

now = datetime.now()
time=now.strftime("%Y%m%d_%H%M%S")


def train_test_initiate(dataset_name: str, epochs: int = 255, 
                        num_layers: int = 4, hidden_channels: int = 34, batch_size: int = 32,
                        lr: float = 0.01, lr_decay_step_size: int = 50, lr_decay_factor: float = 0.5,
                        feat_drop: float = 0.01, mask_rate: float = 0.3, 
                        decoder_type: str = "gin", loss_fn: str = "sce",
                        drop_edge_rate: float = 0.0, replace_rate: float = 0.1, alpha_l: float = 2,
                        seed: int = 42, device: torch.device = device
                        ) -> float:

    train_dataset =PCBDataset(name=dataset_name, split="train")
    in_dim=train_dataset.num_features
    
    # Create the 90/10 split
    if args.pretrain_10_percent:
        print("Pre-training on 10 percent of the training data...")
        pretrain_data , _ = train_dataset.get_split_subsets(train_ratio=0.9)
    else:
        pretrain_data = train_dataset

    train_dataloader = DataLoader(pretrain_data, batch_size=batch_size, shuffle=True)
    model = PreModel(
        in_dim=in_dim,
        num_hidden=hidden_channels,
        num_layers=num_layers,
        feat_drop=feat_drop,
        mask_rate=mask_rate,
        decoder_type=decoder_type,
        loss_fn=loss_fn,
        drop_edge_rate=drop_edge_rate,
        replace_rate=replace_rate,
        alpha_l=alpha_l,
        )
    

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, 
        step_size=lr_decay_step_size,     
        gamma=lr_decay_factor          
        )
    if args.pretrain_10_percent:
        file = f'saved10Percentlog/{dataset_name}'
    else:
        file = f'savedlog/{dataset_name}'
    
    path = Path(file)
    path.mkdir(parents=True, exist_ok=True)

    # Create the directory
    # parents=True: creates missing parent folders (like 'data' and 'reports')
    # exist_ok=True: does nothing if the folder already exists (prevents errors)
    output_file = path / f'{time}_{seed}_{mask_rate}_{epochs}_{batch_size}_{lr}_pretrain_metrics.csv'

    
    with open(output_file, 'w') as f:
        header = "epoch,pretrain_loss\n"
        
        f.write(header)
        for epoch in range(epochs):
            pretrain_loss = train(train_dataloader, model, optimizer, device)
            scheduler.step()
            # if epoch % args.lr_decay_step_size == 0:
            #     for param_group in optimizer.param_groups:
            #         param_group['lr'] = args.lr_decay_factor * param_group['lr']
            print(f'Epoch: {epoch:03d}, Train Loss: {pretrain_loss:.4f}')            
            formated=f'Epoch: {epoch:03d}, Train Loss: {pretrain_loss:.4f}\n'
            f.write(formated)

        save_model(model.encoder, 
                model_path=  path / f'{time}_{seed}_{mask_rate}_{epochs}_{batch_size}_{lr}_{drop_edge_rate}_pretrained_encoderModel.pt')


if __name__ == "__main__": 
    for seed in args.seeds:
        print(f"***** Starting training with seed {seed} *****")  
        seed_everything(seed)
        train_test_initiate(
            dataset_name=args.dataset_name,
            epochs=args.epochs, 
            num_layers=args.num_layers, 
            hidden_channels=args.hidden_channels,
            batch_size=args.batch_size,
            lr=args.lr,
            lr_decay_step_size=args.lr_decay_step_size,
            lr_decay_factor=args.lr_decay_factor,
            feat_drop=args.feat_drop,
            mask_rate=args.mask_rate,
            decoder_type=args.decoder_type,
            loss_fn=args.loss_fn,
            drop_edge_rate=args.drop_edge_rate,
            replace_rate=args.replace_rate,
            alpha_l=args.alpha_l,
            seed=seed
            )

# ./run_graphmae10.sh cpu-epyc-2 ltspice_demos 200 0.2 0.3 
# ./run_graphmae10.sh cpu-epyc-2 kicad_github 200 0.3 0.3
# ./run_graphmae10.sh cpu-epyc-2 ltspice_examples 200 0.5 0.3  

# ./run_graphmae10.sh cpu-epyc-2 ltspice_demos 200 0.2 0.3 
# ./run_graphmae10.sh cpu-epyc-2 kicad_github 200 0.3 0.3
# ./run_graphmae10.sh cpu-epyc-2 ltspice_examples 200 0.5 0.3  

# ./run_graphmae10.sh cpu-epyc-2 ltspice_demos 200 0.2 0.3 
# ./run_graphmae10.sh cpu-epyc-2 kicad_github 200 0.3 0.3
# ./run_graphmae10.sh cpu-epyc-2 ltspice_examples 200 0.5 0.3  


# ./run_graphmae10.sh cpu-epyc-2 ltspice_examples 200 0.5 0.3 
# ./run_graphmae10.sh cpu-epyc-2 ltspice_examples 100 0.5 0.3 
# ./run_graphmae10.sh cpu-epyc-2 ltspice_examples 100 0.5 0.5 
# ./run_graphmae10.sh cpu-epyc-2 kicad_github 200 0.5 0.3  
# ./run_graphmae10.sh cpu-epyc-2 kicad_github 200  
# ./run_graphmae10.sh cpu-epyc-2 kicad_github 100 0.5 0.3 
# ./run_graphmae10.sh cpu-epyc-2 kicad_github 100 0.5 0.5 










# # Default (unfrozen, 5-fold)
# ./run_graphmae10.sh cpu-epyc-2 ltspice_demos 200 0.5 0.3 false








# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --epochs 200 --pretrain_10_percent