import torch
import argparse
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset

from pcb_graph_ssl.GraphMAE.dataset import PCBDataset
from pcb_graph_ssl.GraphMAE.utilits import seed_everything, save_model, load_model, resolve_model_path
from pcb_graph_ssl.GraphMAE.finetune.models import FinetuneModel, make_mlp_head
from pcb_graph_ssl.GraphMAE.finetune.train_eval_function import train, test


parser = argparse.ArgumentParser(description="Fine-tuning with pre-trained GIN as encoder")
parser.add_argument('--pretrained_model_path', type=str, required=True, help='Path to the pre-trained encoder')
parser.add_argument('--epochs', type=int, default=250, help='training epochs')
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.5, help='Dropout probability')
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
parser.add_argument('--pretrain_10_percent', action='store_true',
                    help='If set, finetunes only on the 10 percent slice')
parser.add_argument('--train_ratio', type=float, default=0.9, help='Ratio of training data to use for pre-training (default: 0.9)')
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_dataset_info(dataset):
    """Extract num_features and num_classes, unwrapping Subsets."""
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.num_features, dataset.num_classes


def _get_experiment_log_path(dataset_name: str):
    """One persistent log file per dataset for GraphMAE finetune experiments."""
    log_dir = Path('experiment_logs')
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f'{dataset_name}_graphmae_finetune_experiments.txt'


def _log_experiment(dataset_name: str, resolved_pretrained_path: Path,
                    train_samples: int, test_samples: int, seeds: list, results: dict):
    """Append one experiment entry to the dataset's persistent log file."""
    log_path = _get_experiment_log_path(dataset_name)

    # Extract pretrain info from filename
    try:
        _, _, rest = resolved_pretrained_path.name.split('_', 2)
        mask_rate = rest.split('_')[1]
        drop_edge_rate = rest.split('_')[5]
    except (ValueError, IndexError):
        mask_rate = "unknown"
        drop_edge_rate = "unknown"

    entry = f"""
{'='*70}
  GraphMAE FINETUNE EXPERIMENT  —  {current_time}
{'='*70}
  Dataset:            {dataset_name}
  Device:             {device}
  Pretrained model:   {resolved_pretrained_path}
  Mask rate:          {mask_rate}
  Drop edge rate:     {drop_edge_rate}
  Epochs:             {args.epochs}
  Batch size:         {args.batch_size}
  Learning rate:      {args.lr}
  Dropout:            {args.dropout}
  LR decay step:      {args.lr_decay_step_size}
  LR decay factor:    {args.lr_decay_factor}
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

    last_mlp = make_mlp_head(in_dim=in_dim, hidden_dims=hidden_dim)
    model = FinetuneModel(encoder=encoder, last_mlp=last_mlp)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss()

    # Output path
    time_date, time_clock, rest = resolved_pretrained_path.name.split('_', 2)
    mask_rate = rest.split('_')[1]
    drop_edge_rate = rest.split('_')[5]

    output_file = resolved_pretrained_path.with_name(
        f"{time_date}_{time_clock}_{seed}_{epochs}_{batch_size}_{lr}_preinfo_{mask_rate}_{drop_edge_rate}_{run_tag}.csv"
    )

    best_f1 = 0.0

    with open(output_file, 'w') as f:
        f.write(str(resolved_pretrained_path) + "\n")
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)

        for epoch in range(epochs):
            train_loss = train(train_loader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score = test(
                test_loader, model, criterion
            )
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

            print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, '
                  f'Test Accuracy: {test_accuracy:.4f}, Test F1 Score: {test_f1_score:.4f}, '
                  f'Test Recall: {test_recall_score:.4f}, Test Precision: {test_precision_score:.4f}, '
                  f'LR: {current_lr:.6f}')

            output_line = (
                f'{epoch:03d},{train_loss:.4f},{test_loss:.4f},{test_accuracy:.4f},'
                f'{test_f1_score:.4f},{test_recall_score:.4f},{test_precision_score:.4f}')

            if test_f1_score > best_f1:
                best_f1 = test_f1_score

            f.write(output_line + '\n')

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
        _, finetune_data = train_dataset_full.get_split_subsets(train_ratio=0.9)
    else:
        finetune_data = train_dataset_full

    all_seeds = [s for s, _ in seed_file_pairs]

    # ── Final evaluation: full train → held-out test set ──
    test_f1_scores = []
    best_f1_scores = []

    for seed, file_path in seed_file_pairs:
        print(f"\n{'='*60}")
        print(f"  Training with seed: {seed}")
        print(f"  Encoder: {file_path.name}")
        print(f"{'='*60}")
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

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS")
    print(f"{'='*60}")
    print(f"  Average Best Test F1 Score: {avg_best_f1:.4f}")
    print(f"  Average Test F1 Score:      {avg_f1:.4f}")
    print(f"{'='*60}")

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