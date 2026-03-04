import torch
import argparse

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


from torch_geometric.loader import DataLoader
from torch.nn import Module
from copy import deepcopy
from typing import Callable
from datetime import datetime
from pathlib import Path


from pcb_graph_ssl.dataset import PCBDataset
from pcb_graph_ssl.pre_train_ssl.train_ssl_function import train_ssl
from pcb_graph_ssl.utilits import criterion_fn
from pcb_graph_ssl.utilits import seed_everything, save_model
from pcb_graph_ssl.pre_train_ssl.model_pre import Pre_train_SSL_Model
from pcb_graph_ssl.models import SimpleGIN
from pcb_graph_ssl.models import make_mlp_head




parser= argparse.ArgumentParser(description="Pre-training with GIN as encoder")
parser.add_argument('--dataset_name', type=str, default="ltspice_examples", choices=["kicad_github", "ltspice_demos" , "ltspice_examples"], help='Name of the dataset to use')
parser.add_argument('--aug_type_1', type=str, default="drop_nodes", choices=["drop_nodes", "permute_edges", "mask_nodes", "subgraph", "none"], help='Type of augmentation to use')
parser.add_argument('--aug_prob_1', type=float, default=0.3, help='Augmentation probability')
parser.add_argument('--aug_type_2', type=str, default="none", choices=["drop_nodes", "permute_edges", "mask_nodes", "subgraph", "none"], help='Type of augmentation to use')
parser.add_argument('--aug_prob_2', type=float, default=0.0, help='Augmentation probability')
parser.add_argument('--epochs', type=int, default=255, help='training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--num_layers', type=int, default=4, help='Number of GIN layers')
parser.add_argument('--hidden_channels', type=int, nargs='+', default=34, help='Number of hidden channels per GIN layer')
parser.add_argument('--seeds', type=int, nargs='+', default=[781, 236, 979, 618, 810], help='seeds list for multiple runs')
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
args= parser.parse_args()

now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")

def train_test_initiate_pre(dataset_name: str, 
                        lr: float = 0.01, lr_decay_step_size: int = 50, lr_decay_factor: float = 0.25) -> None:
    

    train_dataset =PCBDataset(name=  dataset_name, split="train")
    train_dataset = train_dataset.shuffle()
    train_dataset_aug1 = deepcopy(train_dataset)
    train_dataset_aug1.aug_type = args.aug_type_1
    train_dataset_aug1.aug_ratio = args.aug_prob_1
    train_dataset_aug2 = deepcopy(train_dataset)
    train_dataset_aug2.aug_type = args.aug_type_2
    train_dataset_aug2.aug_ratio = args.aug_prob_2
    train_dataloader_aug = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    train_dataloader_aug1 = DataLoader(train_dataset_aug1, batch_size=args.batch_size, shuffle=False)
    train_dataloader_aug2 = DataLoader(train_dataset_aug2, batch_size=args.batch_size, shuffle=False)



    in_dim=train_dataset.num_features
    num_classes=train_dataset.num_classes
    encoder = SimpleGIN(in_channels=in_dim, hidden_channels=args.hidden_channels, num_layers=args.num_layers, num_classes=num_classes, last_mlp_layer=False)
    projection_head_mlp = make_mlp_head(in_dim=sum(encoder.hidden_channels), hidden_dims=[encoder.hidden_channels[-1], num_classes])


    model = Pre_train_SSL_Model(encoder=encoder, proj_head=projection_head_mlp)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=lr_decay_step_size,      # lr_decay_step_size
    gamma=lr_decay_factor               # lr_decay_factor
    )
    file = f'saved_pre_and_finetune/{dataset_name}_{args.aug_type_1}_{args.aug_type_2}'
    path = Path(file)
    path.mkdir(parents=True, exist_ok=True)

    # Create the directory
    # parents=True: creates missing parent folders (like 'data' and 'reports')
    # exist_ok=True: does nothing if the folder already exists (prevents errors)
    output_file = path / f'{current_time}_{seed}_{args.aug_prob_1}_{args.aug_prob_2}_{args.epochs}_{args.batch_size}_{args.lr}_metrics.csv'

    # output_file = f"pretraining_saved/metrics/{seed}_{dataset_name}_{args.aug_type_1}_{args.aug_prob_1}_{args.aug_type_2}_{args.aug_prob_2}_{args.epochs}.csv"
    with open(output_file, 'w') as f:
        f.write("epoch,train_loss\n")
                
        for epoch in range(1, args.epochs + 1):
            train_loss=train_ssl(model, train_dataloader_aug1, train_dataloader_aug2, optimizer, criterion_fn)
            scheduler.step()
            print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}')
            f.write(f"{epoch},{train_loss:.4f}\n")

        save_model(model.get_encoder(), 
            model_path=  path / f'{current_time}_{seed}_{args.aug_prob_1}_{args.aug_prob_2}_{args.epochs}_{args.batch_size}_{args.lr}_encoderModel.pt')
                #    model_path=f'pretraining_saved/encoder_models/{seed}_{dataset_name}_{args.aug_type_1}_{args.aug_prob_1}_{args.aug_type_2}_{args.aug_prob_2}.pt',
                #    weights_path=f'pretraining_saved/weights/{seed}_{dataset_name}_{args.aug_type_1}_{args.aug_prob_1}_{args.aug_type_2}_{args.aug_prob_2}.pt')
        

if __name__ == '__main__':
    for seed in args.seeds:
        print(f"Training with seed: {seed}")
        seed_everything(seed)
        train_test_initiate_pre(dataset_name=args.dataset_name, lr=args.lr, lr_decay_step_size=args.lr_decay_step_size, lr_decay_factor=args.lr_decay_factor)
    
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_demos --aug_type_1 drop_nodes  --aug_prob_1 0.3 --aug_type_2 subgraph --aug_prob_2 0.7 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_demos --aug_type_1 drop_nodes  --aug_prob_1 0.3 --aug_type_2 permute_edges --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_demos --aug_type_1 drop_nodes  --aug_prob_1 0.3 --aug_type_2 subgraph --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32

# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name kicad_github --aug_type_1 drop_nodes --aug_prob_1 0.3 --aug_type_2 mask_nodes --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name kicad_github --aug_type_1 drop_nodes --aug_prob_1 0.3 --aug_type_2 permute_edges --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name kicad_github --aug_type_1 drop_nodes --aug_prob_1 0.3 --aug_type_2 subgraph --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32

# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_examples --aug_type_1 drop_nodes --aug_prob_1 0.3 --aug_type_2 mask_nodes --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001  --hidden_channels 32 32 32 32
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_examples --aug_type_1 drop_nodes --aug_prob_1 0.3 --aug_type_2 permute_edges --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_examples --aug_type_1 drop_nodes --aug_prob_1 0.3 --aug_type_2 subgraph --aug_prob_2 0.3 --epochs 255  --seeds 781 236 979 618 810 --num_layers 4 --batch_size 128 --lr 0.001 --hidden_channels 32 32 32 32


# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_examples --aug_type_1 subgraph --aug_prob_1 0.3 --aug_type_2 subgraph --aug_prob_2 0.3 --epochs 100  --seeds 781 236 979 618 810
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name kicad_github --aug_type_1 subgraph --aug_prob_1 0.3 --aug_type_2 subgraph --aug_prob_2 0.3 --epochs 100  --seeds 781 236 979 618 810
# ./run_cpu.sh main_pre.py cpu-epyc-1 --dataset_name ltspice_demos --aug_type_1 subgraph --aug_prob_1 0.3 --aug_type_2 subgraph --aug_prob_2 0.3 --epochs 100  --seeds 781 236 979 618 810 
