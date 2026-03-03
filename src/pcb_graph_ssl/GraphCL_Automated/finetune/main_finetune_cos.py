import torch
import numpy as np
import argparse
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from torch.utils.data import Subset
from sklearn.model_selection import StratifiedKFold

from pcb_graph_ssl.GraphCL_Automated.dataset import PCBDataset, DataLoader
from pcb_graph_ssl.GraphCL_Automated.utilits import seed_everything, save_model, load_model, resolve_model_path
from pcb_graph_ssl.GraphCL_Automated.finetune.models_cos import FinetuneModel, make_mlp_head
from pcb_graph_ssl.GraphCL_Automated.finetune.train_eval_function_cos import train, test


parser = argparse.ArgumentParser(description="Fine-tuning with pre-trained GIN as encoder")
parser.add_argument('--pretrained_model_path', type=str, required=True, help='Path to the pre-trained encoder')
parser.add_argument('--epochs', type=int, default=100, help='training epochs')
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.5, help='Dropout probability')
parser.add_argument('--lr_decay_step_size', type=int, default=10, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
parser.add_argument('--early_stopping', action='store_true', default=True, help='Enable early stopping based on validation F1 score (default: True)')
# parser.add_argument('--no_early_stopping', dest='early_stopping', action='store_false', help='Disable early stopping')
parser.add_argument('--patience', type=int, default=20, help='Early stopping patience (epochs without val F1 improvement)')
parser.add_argument('--min_epochs', type=int, default=10, help='Minimum number of epochs before early stopping can trigger')
parser.add_argument('--freeze_encoder', action='store_true',
                    help='If set, freezes the encoder and only trains the MLP head')
parser.add_argument('--pretrain_10_percent', action='store_true',
                    help='If set, finetunes only on the 10 percent slice')
parser.add_argument('--n_folds', type=int, default=5,
                    help='Number of folds for stratified k-fold cross-validation')
args = parser.parse_args()


now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_dataset_info(dataset):
    """Extract num_features and num_classes, unwrapping Subsets."""
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.num_features, dataset.num_classes


def _get_labels(dataset):
    """Extract integer labels for every sample in *dataset* (handles nested Subsets).

    Reads directly from the InMemoryDataset's collated ``data.y`` tensor
    instead of iterating, so it's fast even for large datasets.
    """
    ds = dataset
    indices = np.arange(len(dataset))
    while isinstance(ds, Subset):
        indices = np.asarray(ds.indices)[indices]
        ds = ds.dataset
    # ds is now the base InMemoryDataset
    return ds.data.y.numpy().ravel()[indices]


def _get_experiment_log_path(dataset_name: str):
    """One persistent log file per dataset for finetune experiments."""
    log_dir = Path('experiment_kfold_cos')
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f'{dataset_name}_finetune_experiments.txt'


def _log_experiment(dataset_name: str, resolved_pretrained_path: Path,
                    train_samples: int, test_samples: int,
                    seeds: list, n_folds: int, results: dict):
    """Append one experiment entry to the dataset's persistent log file."""
    log_path = _get_experiment_log_path(dataset_name)

    entry = f"""
{'='*70}
  FINETUNE EXPERIMENT ({n_folds}-fold CV)  —  {current_time}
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
  K-Fold:             {n_folds}
  Patience:           {args.patience}
  Seeds:              {seeds}
  Train samples:      {train_samples}
  Test samples:       {test_samples}
{'─'*70}
  RESULTS — {n_folds}-FOLD CV  →  held-out test set
{'─'*70}
  Avg Val  F1 (across seeds): {results['avg_val_f1']:.4f} +/- {results['std_val_f1']:.4f}
  Avg Test F1 (across seeds): {results['avg_test_f1']:.4f} +/- {results['std_test_f1']:.4f}
{'─'*70}
  Per-seed breakdown (mean +/- std across folds):
"""
    for r in results['per_seed']:
        entry += (f"    Seed {r['seed']}: "
                  f"Val F1={r['avg_val_f1']:.4f}+/-{r['std_val_f1']:.4f}, "
                  f"Test F1={r['avg_test_f1']:.4f}+/-{r['std_test_f1']:.4f}, "
                  f"Best epochs={r['fold_best_epochs']}\n")

    entry += f"{'='*70}\n\n"

    with open(log_path, 'a') as f:
        f.write(entry)

    print(f"Experiment logged to {log_path}")


# ── Training function (single fold) ─────────────────────────────────────────

def train_test_initiate_finetune(dataset_name: str, resolved_pretrained_path: Path,
                                 lr: float, batch_size: int,
                                 epochs: int, lr_decay_step_size: int,
                                 lr_decay_factor: float, seed: int,
                                 train_loader: DataLoader = None,
                                 val_loader: DataLoader = None,
                                 test_loader: DataLoader = None,
                                 fold: int = 0,
                                 run_tag: str = "finetuned") -> tuple:
    """Train one fold: early-stop on *val_loader*, final eval on *test_loader*.

    Returns
    -------
    (best_val_f1, test_f1, best_epoch)
    """
    # Build model from pretrained encoder
    encoder = load_model(model_path=resolved_pretrained_path)

    in_dim = sum(encoder.hidden_channels)
    _, num_classes = _get_dataset_info(train_loader.dataset)
    hidden_dim = [encoder.hidden_channels[-1], num_classes]

    last_mlp = make_mlp_head(in_dim=in_dim, hidden_dims=hidden_dim, dropout=args.dropout)
    model = FinetuneModel(encoder=encoder, last_mlp=last_mlp, freeze_encoder=args.freeze_encoder)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  |  Encoder frozen: {args.freeze_encoder}  |  Fold: {fold}")
    model = model.to(device)

    if args.freeze_encoder:
        optimizer = torch.optim.Adam(model.last_mlp.parameters(), lr=lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_step_size, gamma=lr_decay_factor)

    criterion = torch.nn.CrossEntropyLoss()

    # Output path
    time_date, time_clock, init_aug_ratio, rest = resolved_pretrained_path.name.split('_', 3)
    gamma_joao = rest.split('_')[-2]
    type_of_aug = rest.split('_')[-3]

    output_file = resolved_pretrained_path.with_name(
        f"{time_date}_{time_clock}_{seed}_fold{fold}_{init_aug_ratio}_{epochs}_{batch_size}_{lr}_{type_of_aug}_{gamma_joao}_{run_tag}.csv"
    )

    best_val_f1 = 0.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    patience = args.patience

    with open(output_file, 'w') as f:
        f.write(str(resolved_pretrained_path) + "\n")
        header = "Epoch,Train Loss,Train Acc,Train F1,Val Loss,Val Acc,Val F1,Val Recall,Val Precision\n"
        f.write(header)

        for epoch in range(epochs):
            train_loss, train_accuracy, train_f1 = train(train_loader, model, optimizer, criterion)
            val_loss, val_accuracy, val_f1, val_recall, val_precision = test(
                val_loader, model, criterion
            )
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

            print(f'Fold: {fold}, Epoch: {epoch:03d}, '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}, Train F1: {train_f1:.4f}, '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Val F1: {val_f1:.4f}, '
                  f'Val Recall: {val_recall:.4f}, Val Precision: {val_precision:.4f}, '
                  f'LR: {current_lr:.6f}')

            output_line = (
                f'{epoch:03d},{train_loss:.4f},{train_accuracy:.4f},{train_f1:.4f},'
                f'{val_loss:.4f},{val_accuracy:.4f},'
                f'{val_f1:.4f},{val_recall:.4f},{val_precision:.4f}')

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                # Save full model state when encoder is trainable, head-only otherwise
                if args.freeze_encoder:
                    best_state = {k: v.clone() for k, v in model.last_mlp.state_dict().items()}
                else:
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            f.write(output_line + '\n')

            if args.early_stopping and epoch >= args.min_epochs and patience_counter >= patience:
                print(f"[Fold {fold}] Early stopping at epoch {epoch}. "
                      f"Best val F1: {best_val_f1:.4f} at epoch {best_epoch}.")
                break

        # ── Restore best checkpoint ──
        if best_state is not None:
            if args.freeze_encoder:
                model.last_mlp.load_state_dict(best_state)
            else:
                model.load_state_dict(best_state)
            print(f"[Fold {fold}] Restored best model from epoch {best_epoch} (Val F1: {best_val_f1:.4f})")

        # ── Final evaluation on held-out test set ──
        test_loss, test_acc, test_f1, test_recall, test_precision = test(
            test_loader, model, criterion
        )
        print(f"[Fold {fold}] Test — F1: {test_f1:.4f}, Acc: {test_acc:.4f}, "
              f"Recall: {test_recall:.4f}, Precision: {test_precision:.4f}")

        f.write(f"\nTest Evaluation (best model from epoch {best_epoch}):\n")
        f.write(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, "
                f"Test F1: {test_f1:.4f}, Test Recall: {test_recall:.4f}, "
                f"Test Precision: {test_precision:.4f}\n")

        save_model(model,
                   model_path=resolved_pretrained_path.with_name(
                       f"{time_date}_{time_clock}_{seed}_fold{fold}_{epochs}_{batch_size}_{lr}_{run_tag}_Model.pt"
                   ))

    print(f"***** Fold {fold} finished for {dataset_name}. Results saved to {output_file} *****")
    return best_val_f1, test_f1, best_epoch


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

    # ── K-Fold Cross-Validation with early stopping ──────────────────────────
    print(f"\nUsing {args.n_folds}-fold stratified cross-validation for early stopping\n")

    seed_results = []

    for seed, file_path in seed_file_pairs:
        print(f"\n{'='*70}")
        print(f"  Seed {seed}: {file_path.name}")
        print(f"{'='*70}")
        seed_everything(seed)

        labels = _get_labels(finetune_data)
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)

        fold_val_f1s = []
        fold_test_f1s = []
        fold_best_epochs = []

        for fold_idx, (train_indices, val_indices) in enumerate(skf.split(np.arange(len(finetune_data)), labels)):
            print(f"\n--- Fold {fold_idx + 1}/{args.n_folds} "
                  f"(train: {len(train_indices)}, val: {len(val_indices)}) ---")

            train_fold = Subset(finetune_data, train_indices.tolist())
            val_fold = Subset(finetune_data, val_indices.tolist())

            train_loader = DataLoader(train_fold, batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(val_fold, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset_full, batch_size=args.batch_size, shuffle=False)

            val_f1, test_f1, best_epoch = train_test_initiate_finetune(
                dataset_name=dataset_name,
                resolved_pretrained_path=file_path,
                lr=args.lr,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr_decay_step_size=args.lr_decay_step_size,
                lr_decay_factor=args.lr_decay_factor,
                seed=seed,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                fold=fold_idx,
            )
            fold_val_f1s.append(val_f1)
            fold_test_f1s.append(test_f1)
            fold_best_epochs.append(best_epoch)

        avg_val_f1 = np.mean(fold_val_f1s)
        avg_test_f1 = np.mean(fold_test_f1s)
        std_val_f1 = np.std(fold_val_f1s)
        std_test_f1 = np.std(fold_test_f1s)

        print(f"\nSeed {seed} summary ({args.n_folds}-fold CV):")
        print(f"  Val  F1: {avg_val_f1:.4f} +/- {std_val_f1:.4f}")
        print(f"  Test F1: {avg_test_f1:.4f} +/- {std_test_f1:.4f}")
        print(f"  Best epochs per fold: {fold_best_epochs}")

        seed_results.append({
            'seed': seed,
            'avg_val_f1': avg_val_f1,
            'avg_test_f1': avg_test_f1,
            'std_val_f1': std_val_f1,
            'std_test_f1': std_test_f1,
            'fold_val_f1s': fold_val_f1s,
            'fold_test_f1s': fold_test_f1s,
            'fold_best_epochs': fold_best_epochs,
        })

    # ── Aggregate across seeds ───────────────────────────────────────────────
    # Each seed's "avg_test_f1" is already the mean across its k folds.
    # Now compute mean ± std of those per-seed means.
    all_avg_val_f1 = np.mean([r['avg_val_f1'] for r in seed_results])
    all_std_val_f1 = np.std([r['avg_val_f1'] for r in seed_results])
    all_avg_test_f1 = np.mean([r['avg_test_f1'] for r in seed_results])
    all_std_test_f1 = np.std([r['avg_test_f1'] for r in seed_results])

    print(f"\n{'='*70}")
    print(f"  FINAL RESULTS ({args.n_folds}-fold CV x {len(seed_results)} seed(s))")
    print(f"{'='*70}")
    print(f"  Val  F1: {all_avg_val_f1:.4f} +/- {all_std_val_f1:.4f}")
    print(f"  Test F1: {all_avg_test_f1:.4f} +/- {all_std_test_f1:.4f}")

    # Save per-run summary
    sorted_items = sorted(files_by_seed.items(), key=lambda item: int(item[0]))
    summary_file = file_dir.with_name(f"{time_stamp}_kfold_finetune_results.txt")
    with open(summary_file, 'w') as f:
        f.write(f"{args.n_folds}-Fold Cross-Validation Finetune Results\n")
        f.write(f"{'='*50}\n\n")
        f.write(f"Val  F1 (across seeds): {all_avg_val_f1:.4f} +/- {all_std_val_f1:.4f}\n")
        f.write(f"Test F1 (across seeds): {all_avg_test_f1:.4f} +/- {all_std_test_f1:.4f}\n")
        f.write(f"\n>>> Report this: Test F1 = {all_avg_test_f1:.4f} +/- {all_std_test_f1:.4f} <<<\n\n")

        for r in seed_results:
            f.write(f"Seed {r['seed']}:\n")
            f.write(f"  Val  F1: {r['avg_val_f1']:.4f} +/- {r['std_val_f1']:.4f}\n")
            f.write(f"  Test F1: {r['avg_test_f1']:.4f} +/- {r['std_test_f1']:.4f}\n")
            f.write(f"  Best epochs per fold: {r['fold_best_epochs']}\n")
            for fi, (vf, tf) in enumerate(zip(r['fold_val_f1s'], r['fold_test_f1s'])):
                f.write(f"    Fold {fi}: Val F1={vf:.4f}, Test F1={tf:.4f}\n")
            f.write("\n")

        f.write(f"{'='*50}\n")
        f.write("Pre-training files processed per seed:\n")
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
        n_folds=args.n_folds,
        results={
            "avg_val_f1": all_avg_val_f1,
            "std_val_f1": all_std_val_f1,
            "avg_test_f1": all_avg_test_f1,
            "std_test_f1": all_std_test_f1,
            "per_seed": seed_results,
        },
    )

# ______________
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/kicad_github/20260301_080050_236_0.2_200_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/kicad_github/20260301_183325_236_0.4_200_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/kicad_github/20260301_185707_236_0.5_50_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 


# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/ltspice_demos/20260301_075116_236_0.2_200_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/ltspice_demos/20260301_183325_236_0.4_200_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/ltspice_demos/20260301_185707_236_0.5_50_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 


# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/ltspice_examples/20260301_203235_236_0.2_200_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/ltspice_examples/20260301_203312_236_0.4_200_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent 
# ./run_cpu_safe.sh finetune/main_finetune.py cpu-epyc-2  --pretrained_model_path "src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/ltspice_examples/20260301_203321_236_0.5_50_32_0.01_sample_0.1_encoderModel.pt" --pretrain_10_percent



# ___________________cos
# ./run_cpu_safe.sh finetune/main_finetune_cos.py cpu-epyc-1 --pretrained_model_path "savedcos/kicad_github/20260303_004519_236_0.2_100_128_0.001_sample_0.1_encoderModel.pt"  --batch_size 128 --lr 0.001 --epochs 100 
# ./run_cpu_safe.sh finetune/main_finetune_cos.py cpu-epyc-1 --pretrained_model_path "savedcos/ltspice_demos/20260303_004519_236_0.2_100_128_0.001_sample_0.1_encoderModel.pt"  --batch_size 128 --lr 0.001 --epochs 100 
# ./run_cpu_safe.sh finetune/main_finetune_cos.py cpu-epyc-1 --pretrained_model_path "savedcos/ltspice_examples/20260303_004519_236_0.2_100_128_0.001_sample_0.1_encoderModel.pt"  --batch_size 128 --lr 0.001 --epochs 100 

