import torch
import numpy as np
import argparse
from datetime import datetime
from pathlib import Path
from collections import defaultdict

from pcb_graph_ssl.GraphCL_Automated.dataset import PCBDataset, DataLoader
from pcb_graph_ssl.GraphCL_Automated.utilits import seed_everything, save_model, load_model, resolve_model_path
from pcb_graph_ssl.GraphCL_Automated.finetune.models import FinetuneModel, make_mlp_head
from pcb_graph_ssl.GraphCL_Automated.finetune.train_eval_function import train, test


parser = argparse.ArgumentParser(description="Fine-tuning with pre-trained GIN as encoder")
parser.add_argument('--pretrained_model_path', type=str, required=True, help='Path to the pre-trained encoder')
parser.add_argument('--epochs', type=int, default=100, help='training epochs')
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.5, help='Dropout probability')
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
parser.add_argument('--patience', type=int, default=15, help='Early stopping patience (epochs without test F1 improvement)')
parser.add_argument('--freeze_encoder', action='store_true',
                    help='If set, freezes the encoder and only trains the MLP head')
parser.add_argument('--pretrain_10_percent', action='store_true',
                    help='If set, finetunes only on the 10 percent slice')
args = parser.parse_args()


now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_dataset_info(dataset):
    """Extract num_features and num_classes, unwrapping Subsets."""
    from torch.utils.data import Subset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.num_features, dataset.num_classes


def _get_experiment_log_path(dataset_name: str):
    """One persistent log file per dataset for finetune experiments."""
    log_dir = Path('experiment_logs')
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f'{dataset_name}_finetune_experiments.txt'


def _log_experiment(dataset_name: str, resolved_pretrained_path: Path,
                    train_samples: int, test_samples: int, seeds: list, results: dict):
    """Append one experiment entry to the dataset's persistent log file."""
    log_path = _get_experiment_log_path(dataset_name)

    entry = f"""
{'='*70}
  FINETUNE EXPERIMENT  —  {current_time}
{'='*70}
  Dataset:            {dataset_name}
  Pretrained model:   {resolved_pretrained_path}
  Epochs:             {args.epochs}
  Batch size:         {args.batch_size}
  Learning rate:      {args.lr}
  Dropout:            {args.dropout}
  LR decay step:      {args.lr_decay_step_size}
  LR decay factor:    {args.lr_decay_factor}
  Freeze encoder:     {args.freeze_encoder}
  Pretrain 10%:       {args.pretrain_10_percent}
  Seeds:              {seeds}
  Train samples:      {train_samples}
  Test samples:       {test_samples}
{'─'*70}
  RESULTS — FINAL EVALUATION (full train → held-out test set)
{'─'*70}
  Avg Test F1:        {results['avg_f1']:.4f}
  Avg Best F1:        {results['avg_best_f1']:.4f}
{'─'*70}
  Per-seed breakdown:
"""
    for seed, f1, best in zip(seeds, results['test_f1'], results['best_f1']):
        entry += f"    Seed {seed}: F1={f1:.4f}, Best F1={best:.4f}\n"

    entry += f"{'='*70}\n\n"

    with open(log_path, 'a') as f:
        f.write(entry)

    print(f"Experiment logged to {log_path}")


# ── Training function ────────────────────────────────────────────────────────

def train_test_initiate_finetune(dataset_name: str, resolved_pretrained_path: Path,
                                 lr: float, batch_size: int,
                                 epochs: int, lr_decay_step_size: int,
                                 lr_decay_factor: float, seed: int,
                                 train_loader: DataLoader = None,
                                 test_loader: DataLoader = None,
                                 run_tag: str = "finetuned") -> tuple:

    # Build model from pretrained encoder
    encoder = load_model(model_path=resolved_pretrained_path)

    in_dim = sum(encoder.hidden_channels)
    _, num_classes = _get_dataset_info(train_loader.dataset)
    hidden_dim = [encoder.hidden_channels[-1], num_classes]

    last_mlp = make_mlp_head(in_dim=in_dim, hidden_dims=hidden_dim, dropout=args.dropout)
    model = FinetuneModel(encoder=encoder, last_mlp=last_mlp, freeze_encoder=args.freeze_encoder)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  |  Encoder frozen: {args.freeze_encoder}")
    model = model.to(device)

    if args.freeze_encoder:
        optimizer = torch.optim.Adam(model.last_mlp.parameters(), lr=lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_step_size, gamma=lr_decay_factor)
    criterion = torch.nn.CrossEntropyLoss()

    # Output path
    time_date, time_clock, init_aug_ratio, rest = resolved_pretrained_path.name.split('_', 3)
    gamma_joao = rest.split('_')[-2]
    type_of_aug = rest.split('_')[-3]

    output_file = resolved_pretrained_path.with_name(
        f"{time_date}_{time_clock}_{seed}_{init_aug_ratio}_{epochs}_{batch_size}_{lr}_{type_of_aug}_{gamma_joao}_{run_tag}.csv"
    )

    best_f1 = 0.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    patience = args.patience

    with open(output_file, 'w') as f:
        f.write(str(resolved_pretrained_path) + "\n")
        header = "Epoch,Train Loss,Train Accuracy,Train F1,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)

        for epoch in range(epochs):
            train_loss, train_accuracy, train_f1 = train(train_loader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score = test(
                test_loader, model, criterion
            )
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

            print(f'Epoch: {epoch:03d}, '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}, Train F1: {train_f1:.4f}, '
                  f'Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.4f}, Test F1: {test_f1_score:.4f}, '
                  f'Test Recall: {test_recall_score:.4f}, Test Precision: {test_precision_score:.4f}, '
                  f'LR: {current_lr:.6f}')

            output_line = (
                f'{epoch:03d},{train_loss:.4f},{train_accuracy:.4f},{train_f1:.4f},'
                f'{test_loss:.4f},{test_accuracy:.4f},'
                f'{test_f1_score:.4f},{test_recall_score:.4f},{test_precision_score:.4f}')

            if test_f1_score > best_f1:
                best_f1 = test_f1_score
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.last_mlp.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            f.write(output_line + '\n')

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}. Best test F1: {best_f1:.4f} at epoch {best_epoch}.")
                break

        # Restore best head weights before saving
        if best_state is not None:
            model.last_mlp.load_state_dict(best_state)
            print(f"Restored best model from epoch {best_epoch} (Test F1: {best_f1:.4f})")

        save_model(model,
                   model_path=resolved_pretrained_path.with_name(
                       f"{time_date}_{time_clock}_{seed}_{epochs}_{batch_size}_{lr}_{run_tag}_Model.pt"
                   ))

    print(f"***** Training finished for {dataset_name}. Results saved to {output_file} *****")
    return test_f1_score, best_f1


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print(args.pretrained_model_path)

    resolved_path = resolve_model_path(args.pretrained_model_path)
    if not Path(resolved_path).exists():
        checked = [args.pretrained_model_path, resolved_path]
        raise FileNotFoundError(
            f"Pretrained model not found. Checked paths: {checked}.\n"
            "Please provide an absolute path or a path relative to the repository root."
        )

    file_dir = Path(resolved_path)
    files_by_seed = defaultdict(list)

    time_date, time_clock = file_dir.name.split('_')[0], file_dir.name.split('_')[1]
    time_stamp = f"{time_date}_{time_clock}"

    dataset_name = f"{file_dir.parent.name.split('_')[0]}_{file_dir.parent.name.split('_')[1]}"

    # Collect all pretrained encoder files for this timestamp
    seed_file_pairs = []
    for file_path in sorted(file_dir.parent.glob(f"{time_stamp}_*_encoderModel.pt")):
        parts = file_path.name.split('_')
        seed = int(parts[2])
        files_by_seed[seed].append(file_path.name)
        seed_file_pairs.append((seed, file_path))
        print(f"Pretrained model for seed {seed}: {file_path.name}")

    # Load datasets
    train_dataset_full = PCBDataset(name=dataset_name, split="train")
    test_dataset_full = PCBDataset(name=dataset_name, split="test")

    if args.pretrain_10_percent:
        print("Finetuning on only 10 percent of the training data.")
        _, finetune_data = train_dataset_full.get_split_subsets(pretrain_ratio=0.9)
    else:
        finetune_data = train_dataset_full

    all_seeds = [s for s, _ in seed_file_pairs]

    # ── Final evaluation: full train → held-out test set ──
    test_f1_scores = []
    best_f1_scores = []

    for seed, file_path in seed_file_pairs:
        print(f"Training with seed: {seed}")
        seed_everything(seed)

        train_loader = DataLoader(finetune_data, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset_full, batch_size=args.batch_size, shuffle=False)

        test_f1_score, best_f1_score = train_test_initiate_finetune(
            dataset_name=dataset_name,
            resolved_pretrained_path=file_path,
            lr=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr_decay_step_size=args.lr_decay_step_size,
            lr_decay_factor=args.lr_decay_factor,
            seed=seed,
            train_loader=train_loader,
            test_loader=test_loader,
        )
        test_f1_scores.append(test_f1_score)
        best_f1_scores.append(best_f1_score)

    avg_f1 = sum(test_f1_scores) / len(test_f1_scores)
    avg_best_f1 = sum(best_f1_scores) / len(best_f1_scores)

    print(f"***** Average Best Test F1 Score: {avg_best_f1:.4f} *****")
    print(f"***** Average Test F1 Score: {avg_f1:.4f} *****")

    # Save per-run summary
    sorted_items = sorted(files_by_seed.items(), key=lambda item: int(item[0]))
    summary_file = file_dir.with_name(f"{time_stamp}_avg_finetune_results.txt")
    with open(summary_file, 'w') as f:
        f.write(f"Average Test F1 Score:      {avg_f1:.4f}\n")
        f.write(f"Average Best Test F1 Score: {avg_best_f1:.4f}\n")
        f.write("\n" + "=" * 30 + "\n")
        f.write("Pre-training files processed per seed:\n")
        f.write("=" * 30 + "\n")
        for seed, files in sorted_items:
            file_list_str = ", ".join(files)
            f.write(f"Seed {seed}: {file_list_str}\n")

    print(f"Results saved to: {summary_file}")

    # Log to persistent experiment file
    _log_experiment(
        dataset_name=dataset_name,
        resolved_pretrained_path=file_dir,
        train_samples=len(finetune_data),
        test_samples=len(test_dataset_full),
        seeds=all_seeds,
        results={
            "avg_f1": avg_f1,
            "avg_best_f1": avg_best_f1,
            "test_f1": test_f1_scores,
            "best_f1": best_f1_scores,
        },
    )

# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "saved10Percentlog/ltspice_demos/20260301_183325_236_0.4_200_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent --freeze_encoder
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "saved10Percentlog/ltspice_demos/20260301_185707_236_0.5_50_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent --freeze_encoder 


# Frozen encoder (head-only training) — default behavior before was always frozen
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2 --pretrained_model_path "..." --freeze_encoder --pretrain_10_percent


# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "saved10Percentlog/ltspice_demos/20260301_185707_781_0.5_50_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "saved10Percentlog/kicad_github/20260301_185707_781_0.5_50_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent