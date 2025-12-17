import torch
import argparse
from datetime import datetime
from typing import Callable
import os
from pathlib import Path
from collections import defaultdict

import torch_geometric.data as Data
from torch_geometric.loader import DataLoader
from pcb_graph_ssl.dataset import PCBDataset
from pcb_graph_ssl.pre_train_ssl.model_pre import Pre_train_SSL_Model
from pcb_graph_ssl.finetune.model_finetune import FinetuneModel
from pcb_graph_ssl.models import make_mlp_head
from pcb_graph_ssl.train_eval_function import train, test

from pcb_graph_ssl.utilits import seed_everything, load_model, save_model, resolve_model_path

 

parser = argparse.ArgumentParser(description="Fine-tuning with pre-trained GIN as encoder")
# parser.add_argument('--dataset_name', type=str, default="ltspice_examples", choices=["kicad_github", "ltspice_demos" , "ltspice_examples"], help='Name of the dataset to use')
parser.add_argument('--pretrained_model_path', type=str, required=True, help='Path to the pre-trained encoder')
parser.add_argument('--epochs', type=int, default=250, help='training epochs')
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
# parser.add_argument('--seeds', type=int, nargs='+', default=[862], help='seeds list for multiple runs')
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
args= parser.parse_args()


# args.pretrained_model_path = 'saved_pre_and_finetune/ltspice_demos_drop_nodes_permute_edges/20251215_135029_236_0.3_0.3_255_32_0.01_encoderModel.pt'
# args.pretrained_model_path = 'saved_pre_and_finetune/kicad_github_drop_nodes_permute_edges/20251215_152010_236_0.3_0.3_255_32_0.01_encoderModel.pt'
# args.pretrained_model_path = 'saved_pre_and_finetune/ltspice_demos_drop_nodes_mask_nodes/20251215_030501_236_0.3_0.3_255_32_0.01_encoderModel.pt'


now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")
def train_test_initiate_finetune(dataset_name: str, resolved_pretrained_path : str,
                                lr: float, batch_size: int,
                                epochs: int, seed: int
          ) -> list[float]:
    train_dataset = PCBDataset(name = dataset_name, split="train")
    test_dataset = PCBDataset(name = dataset_name, split="test")

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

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

    time_date, time_clock, rest  = resolved_pretrained_path.name.split('_', 2)

    output_file = resolved_pretrained_path.with_name(f"{time_date}_{time_clock}_{seed}_{epochs}_{batch_size}_{lr}_finetuned.csv")
    
    # output_file = f"finetune_saved/metrics/{dataset_name}_{seed}_{lr}_{args.lr_decay_factor}_{args.lr_decay_factor}.csv"

    with open(output_file, 'w') as f:
        f.write(str(resolved_pretrained_path) + "\n")
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision,Test F1 Estimate\n"
        f.write(header)
        best_f1_score = 0.0
        best_f1_estimate = 0.0

        for epoch in range(epochs):
            train_loss = train(train_dataloader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score, test_f1_estimate = test(test_dataloader, model, criterion)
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
        # model_description = f"{dataset_name}_finetuned_from_{Path(resolved_pretrained_path).stem}"
        save_model(model, 
                   model_path=resolved_pretrained_path.with_name(f"{time_date}_{time_clock}_{seed}_{epochs}_{batch_size}_{lr}_finetunedModel.pt"))
    print(f"***** Training finished for {dataset_name}. Results saved to {output_file} *****") 
    # print(f'The final test f1 score: {test_f1_score:.4f}, final estimate: {test_f1_estimate:.4f}')
    return test_f1_score, test_f1_estimate, best_f1_score, best_f1_estimate

if __name__ == '__main__':
    test_f1_scores=[]
    test_f1_estimates=[]
    best_f1_estimates=[]
    best_f1_scores=[]
    print(args.pretrained_model_path)



    # resolved_pretrained_path = resolve_model_path(pretrained_model_path)
    # print(f"Original path: {pretrained_model_path}")
    # print(f"Resolved path: {resolved_pretrained_path}")
    # print(f"Resolved path exists: {Path(resolved_pretrained_path).exists()}")
    resolved_path = resolve_model_path(args.pretrained_model_path)
    if not Path(resolved_path).exists():
        checked = [args.pretrained_model_path, resolved_path]
        raise FileNotFoundError(
            f"Pretrained model not found. Checked paths: {checked}.\nPlease provide an absolute path or a path relative to the repository root."
        )
    
    file_dir = Path(resolved_path)
    files_by_seed = defaultdict(list)

    time_date, time_clock = file_dir.name.split('_')[0] , file_dir.name.split('_')[1]
    time_stamp = f"{time_date}_{time_clock}"

    dataset_name = f"{file_dir.parent.name.split('_')[0]}_{file_dir.parent.name.split('_')[1]}"

    for file_path in file_dir.parent.glob(f"{time_stamp}_*_encoderModel.pt"):
        parts = file_path.name.split('_')
        seed = int(parts[2])
        files_by_seed[seed].append(file_path.name)
        print(f"pretrained model for seed {seed}: {file_path.name}")
    # for seed in args.seeds:
    #     print(f"Training with seed: {seed}")
        seed_everything(seed)
        test_f1_score, test_f1_estimate, best_f1_score, best_f1_estimate = train_test_initiate_finetune(dataset_name=dataset_name, resolved_pretrained_path=file_path,
                                     lr=args.lr, batch_size=args.batch_size,
                                     epochs=args.epochs, seed=seed)
        test_f1_scores.append(test_f1_score)
        test_f1_estimates.append(test_f1_estimate)
        best_f1_scores.append(best_f1_score)
        best_f1_estimates.append(best_f1_estimate)
    avg_f1= sum(test_f1_scores)/len(test_f1_scores)
    avg_f1_est= sum(test_f1_estimates)/len(test_f1_estimates)
    avg_best_f1= sum(best_f1_scores)/len(best_f1_scores)
    avg_best_f1_est= sum(best_f1_estimates)/len(best_f1_estimates)

    sorted_items = sorted(files_by_seed.items(), key=lambda item: int(item[0]))
    with open(file_dir.with_name(f"{time_stamp}_avg_finetune_results.txt"), 'w') as f:
        # f.write(f"Average Test F1 Score over seeds {args.seeds}: {avg_f1:.4f}\n")
        # f.write(f"Average Test F1 Estimate over seeds {args.seeds}: {avg_f1_est:.4f}\n")
        # f.write(f"Average Best Test F1 Score over seeds {args.seeds}: {avg_best_f1:.4f}\n")
        # f.write(f"Average Best Test F1 Estimate over seeds {args.seeds}: {avg_best_f1_est:.4f}\n")
        # 1. Write the Summary Statistics
        f.write(f"Average Test F1 Score:    {avg_f1:.4f}\n")
        f.write(f"Average Test F1 Estimate: {avg_f1_est:.4f}\n")
        f.write(f"Average Best Test F1 Score: {avg_best_f1:.4f}\n")
        f.write(f"Average Best Test F1 Estimate: {avg_best_f1_est:.4f}\n")

        f.write("\n" + "="*30 + "\n")
        f.write("pre training files Processed per Seed:\n")
        f.write("="*30 + "\n")
        for seed, files in sorted_items:
            file_list_str = ", ".join(files) 
            f.write(f"Seed {seed}: {file_list_str}\n")

    print([seed for seed, _ in sorted_items])
    print(f"***** Average Best Test F1 Score: {avg_best_f1:.4f} *****")
    print(f"***** Average Best Test F1 Estimate: {avg_best_f1_est:.4f} *****")
    print(f"***** Average Test F1 Score: {avg_f1:.4f} *****")    
    print(f"***** Average Test F1 Estimate: {avg_f1_est:.4f} *****")

    print(f"Results saved to: {file_dir.with_name(f'{time_stamp}_avg_finetune_results.txt')}")

# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_demos_drop_nodes_mask_nodes/20251215_030501_236_0.3_0.3_255_32_0.01_encoder_model.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_examples_drop_nodes_permute_edges/20251215_160610_236_0.3_0.3_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_examples_drop_nodes_permute_edges/20251215_160610_236_0.3_0.3_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_demos_drop_nodes_subgraph/20251215_221014_781_0.3_0.3_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_demos_drop_nodes_subgraph/20251215_231308_810_0.3_0.7_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_demos_drop_nodes_none/20251215_234829_810_0.3_0.0_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_demos_drop_nodes_drop_nodes/20251216_000719_810_0.3_0.3_255_32_0.01_encoderModel.pt


# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/kicad_github_drop_nodes_mask_nodes/20251216_003722_810_0.3_0.3_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/kicad_github_drop_nodes_permute_edges/20251216_004118_810_0.3_0.3_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/kicad_github_drop_nodes_subgraph/20251216_004212_810_0.3_0.3_255_32_0.01_encoderModel.pt

# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path src/pcb_graph_ssl/saved_pre_and_finetune/ltspice_examples_drop_nodes_permute_edges/20251215_160610_236_0.3_0.3_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-8 --pretrained_model_path saved_pre_and_finetune/ltspice_examples_drop_nodes_mask_nodes/20251216_011722_236_0.3_0.3_255_32_0.01_encoderModel.pt
# ./run_cpu-Copy1.sh finetune/main_finetune.py cpu-epyc-5 --pretrained_model_path saved_pre_and_finetune/ltspice_examples_drop_nodes_subgraph/20251216_025422_236_0.3_0.3_255_32_0.01_encoderModel.pt