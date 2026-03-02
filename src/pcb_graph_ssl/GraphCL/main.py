import torch
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset
from sklearn.model_selection import StratifiedKFold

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
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--num_layers', type=int, default=4, help='Number of GIN layers')
parser.add_argument('--hidden_channels', type=int, default=34, help='Number of hidden channels per GIN layer')
parser.add_argument('--seeds', type=int, nargs='+', default=[781, 236, 979, 618, 810], help='seeds list for multiple runs')
parser.add_argument('--lr_decay_step_size', type=int, default=50, help='Step size for learning rate decay')
parser.add_argument('--lr_decay_factor', type=float, default=0.5, help='Decay factor for learning rate decay')
parser.add_argument('--pretrain_10_percent', action='store_true', 
                    help='If set, pre-trains on only 10 percent of the training data (default: False)')
parser.add_argument('--pretrain_ratio', type=float, default=0.9,
                    help='Ratio of data used for pre-training split (default: 0.9, finetune gets 1-ratio)')
parser.add_argument('--last_mlp_layer', action='store_true', 
                    help='If set, uses a single linear layer head instead of a 2-layer MLP (default: False)')
parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate for GIN layers and MLP head')
parser.add_argument('--k_folds', type=int, default=0, help='Number of folds for cross-validation (0 = disabled, uses separate test set)')
parser.add_argument('--early_stopping', action='store_true', default=True, help='Enable early stopping based on validation F1 score (default: True)')
parser.add_argument('--no_early_stopping', dest='early_stopping', action='store_false', help='Disable early stopping')
parser.add_argument('--patience', type=int, default=20, help='Early stopping patience: epochs with no val F1 improvement before stopping')
parser.add_argument('--min_epochs', type=int, default=10, help='Minimum number of epochs before early stopping can trigger')
parser.add_argument('--n_folds', type=int, default=5, help='Number of folds for stratified k-fold cross-validation (used for validation-based early stopping in standard mode)')
args= parser.parse_args()


Full_dataset = PCBDataset(name=args.dataset_name, split="train")
test_dataset = PCBDataset(name=args.dataset_name, split="test")

if args.pretrain_10_percent:
    _ , train_dataset = Full_dataset.get_split_subsets(pretrain_ratio=args.pretrain_ratio)
else:
    train_dataset = Full_dataset

train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

now = datetime.now()
current_time = now.strftime("%Y%m%d_%H%M%S")


def _get_dataset_info(dataset):
    """Extract in_dim and num_classes from a dataset or Subset."""
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.num_features, dataset.num_classes


def _get_log_dir(is_kfold=False):
    """Return the log directory path."""
    if args.pretrain_10_percent:
        base = f'saved10Percentlog/{args.dataset_name}'
    elif is_kfold:
        base = f'savedlog_kfold/{args.dataset_name}'
    else:
        base = f'savedlog/{args.dataset_name}'
    path = Path(base)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_experiment_log_path():
    """Return the path to the single persistent experiment log for this dataset.
    One file per dataset, appended to over time."""
    log_dir = Path('experiment_logs_kfold')
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f'{args.dataset_name}_experiments.txt'


def _log_experiment(results: dict):
    """Append one experiment entry to the dataset's persistent log file."""
    log_path = _get_experiment_log_path()

    entry = f"""
{'='*70}
  EXPERIMENT  —  {current_time}
{'='*70}
  Dataset:            {args.dataset_name}
  Device:             {device}
  Epochs:             {args.epochs}
  Batch size:         {args.batch_size}
  Learning rate:      {args.lr}
  Num layers:         {args.num_layers}
  Hidden channels:    {args.hidden_channels}
  Dropout:            {args.dropout}
  MLP head:           {args.last_mlp_layer}
  Seeds:              {args.seeds}
  LR decay step:      {args.lr_decay_step_size}
  LR decay factor:    {args.lr_decay_factor}
  Pretrain 10%:       {args.pretrain_10_percent}
  Pretrain ratio:     {args.pretrain_ratio if args.pretrain_10_percent else 'N/A (using full train set)'}
  K-Folds:            {args.k_folds if args.k_folds > 1 else 'disabled (hyperparam search)'}
  N-Folds (val):      {args.n_folds}
  Early stopping:     {args.early_stopping}
  Patience:           {args.patience if args.early_stopping else 'N/A'}
  Min epochs:         {args.min_epochs if args.early_stopping else 'N/A'}
  Train samples:      {len(train_dataset)}
  Test samples:       {len(test_dataset)}
{'─'*70}
  RESULTS
{'─'*70}
"""
    if results.get("mode") == "kfold":
        entry += f"""  Mode:               {results['k']}-Fold Cross-Validation (hyperparameter selection)
  NOTE:               Test set NOT used. Validation is on held-out folds of train set.
  Mean F1 (last):     {results['global_mean_f1']:.4f} ± {results['global_std_f1']:.4f}
  Mean Best F1:       {results['global_mean_best_f1']:.4f} ± {results['global_std_best_f1']:.4f}
{'─'*70}
  Per-seed breakdown:
"""
        for seed, cv in zip(args.seeds, results['all_seed_results']):
            entry += (
                f"    Seed {seed}: Mean F1={cv['mean_f1']:.4f} ± {cv['std_f1']:.4f}, "
                f"Mean Best F1={cv['mean_best_f1']:.4f} ± {cv['std_best_f1']:.4f}\n"
                f"               Fold F1s:      {[f'{v:.4f}' for v in cv['fold_f1']]}\n"
                f"               Fold Best F1s: {[f'{v:.4f}' for v in cv['fold_best_f1']]}\n"
            )
    else:
        entry += f"""  Mode:               FINAL EVALUATION ({args.n_folds}-fold CV early stopping → held-out test set)
  NOTE:               Early stopping on validation fold, final eval on unseen test set.
  Test F1 (across seeds): {results['avg_f1']:.4f} +/- {results['std_f1']:.4f}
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


def train_test_initiate(train_loader: DataLoader, val_loader: DataLoader,
                        test_loader: DataLoader = None,
                        epochs: int = 255,
                        num_layers: int = 4, hidden_channels: int = 34, batch_size: int = 128,
                        lr: float = 0.01, seed: int = 42, run_tag: str = "Baseline",
                        fold: int = 0, save_artifacts: bool = True) -> tuple:
    """Train one fold: early-stop on *val_loader*, final eval on *test_loader*.

    Returns (best_val_f1, test_f1, best_epoch)
    """
    in_dim, num_classes = _get_dataset_info(train_loader.dataset)

    model = SimpleGIN(in_channels=in_dim, hidden_channels=hidden_channels, num_layers=num_layers, num_classes=num_classes, dropout=args.dropout, last_mlp_layer=args.last_mlp_layer)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_step_size, gamma=args.lr_decay_factor)
    is_kfold = args.k_folds > 1
    path = _get_log_dir(is_kfold=is_kfold)

    output_file = path / f'{current_time}_{seed}_fold{fold}_{epochs}_{batch_size}_{lr}_{run_tag}_metrics.csv'

    best_val_f1 = 0.0
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0
    stopped_epoch = None

    with open(output_file, 'w') as f:
        header = "Epoch,Train Loss,Val Loss,Val Accuracy,Val F1 Score,Val Recall,Val Precision\n"
        f.write(header)

        for epoch in range(epochs):
            train_loss = train(train_loader, model, optimizer, criterion)
            val_loss, val_accuracy, val_f1_score, val_recall_score, val_precision_score = test(val_loader, model, criterion)
            scheduler.step()

            print(f'Fold: {fold}, Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, '
                  f'Val Acc: {val_accuracy:.4f}, Val F1: {val_f1_score:.4f}, '
                  f'Val Recall: {val_recall_score:.4f}, Val Precision: {val_precision_score:.4f}')

            output_line = (
                f'{epoch:03d},{train_loss:.4f},{val_loss:.4f},{val_accuracy:.4f},'
                f'{val_f1_score:.4f},{val_recall_score:.4f},{val_precision_score:.4f}')

            if val_f1_score > best_val_f1:
                best_val_f1 = val_f1_score
                best_epoch = epoch
                epochs_without_improvement = 0
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                epochs_without_improvement += 1

            f.write(output_line + '\n')

            # Early stopping check
            if args.early_stopping and epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
                stopped_epoch = epoch
                print(f'[Fold {fold}] Early stopping at epoch {epoch} '
                      f'(no val F1 improvement for {args.patience} epochs, best Val F1: {best_val_f1:.4f})')
                break

        # Restore best model weights
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f'[Fold {fold}] Restored best model from epoch {best_epoch} (Val F1: {best_val_f1:.4f})')

        # Final evaluation on held-out test set
        test_f1 = 0.0
        if test_loader is not None:
            test_loss, test_acc, test_f1, test_recall, test_precision = test(test_loader, model, criterion)
            print(f'[Fold {fold}] Test — F1: {test_f1:.4f}, Acc: {test_acc:.4f}, '
                  f'Recall: {test_recall:.4f}, Precision: {test_precision:.4f}')
            f.write(f"\nTest Evaluation (best model from epoch {best_epoch}):\n")
            f.write(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, "
                    f"Test F1: {test_f1:.4f}, Test Recall: {test_recall:.4f}, "
                    f"Test Precision: {test_precision:.4f}\n")

        if save_artifacts:
            actual_epochs = stopped_epoch + 1 if stopped_epoch is not None else epochs
            save_model(model,
                    model_path=path / f'{current_time}_{seed}_fold{fold}_{actual_epochs}_{batch_size}_{num_layers}_{hidden_channels}_{lr}_{run_tag}.pt')

    total_epochs = stopped_epoch + 1 if stopped_epoch is not None else epochs
    print(f"***** Fold {fold} finished for {args.dataset_name} after {total_epochs}/{epochs} epochs. *****")
    return best_val_f1, test_f1, best_epoch


def _extract_labels(dataset):
    """Extract integer class labels from a dataset or Subset."""
    labels = []
    for i in range(len(dataset)):
        y = dataset[i].y
        labels.append(int(y.item()) if torch.is_tensor(y) else int(y))
    return np.array(labels)


def run_kfold_for_seed(dataset, seed: int, k: int):
    """Run stratified K-fold CV on 'dataset' for a single seed (hyperparameter search only, no test eval)."""
    seed_everything(seed)
    labels = _extract_labels(dataset)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    fold_f1 = []
    fold_best_f1 = []

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        print(f"\n{'='*60}")
        print(f"  Seed {seed} | Fold {fold_id}/{k} | "
              f"Train: {len(train_idx)} | Val: {len(val_idx)}")
        print(f"{'='*60}")

        fold_train = Subset(dataset, train_idx.tolist())
        fold_val = Subset(dataset, val_idx.tolist())

        fold_train_loader = DataLoader(fold_train, batch_size=args.batch_size, shuffle=True)
        fold_val_loader = DataLoader(fold_val, batch_size=args.batch_size, shuffle=False)

        val_f1, _, best_epoch = train_test_initiate(
            train_loader=fold_train_loader,
            val_loader=fold_val_loader,
            test_loader=None,
            epochs=args.epochs,
            num_layers=args.num_layers,
            hidden_channels=args.hidden_channels,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=seed,
            fold=fold_id,
            run_tag=f"kfold_{fold_id}of{k}",
            save_artifacts=False,
        )

        fold_f1.append(val_f1)
        fold_best_f1.append(val_f1)  # best_val_f1 is already the best

        print(f"  Fold {fold_id} => Val F1: {val_f1:.4f} (best epoch: {best_epoch})")

    return {
        "fold_f1": fold_f1,
        "fold_best_f1": fold_best_f1,
        "mean_f1": float(np.mean(fold_f1)),
        "std_f1": float(np.std(fold_f1, ddof=1)) if k > 1 else 0.0,
        "mean_best_f1": float(np.mean(fold_best_f1)),
        "std_best_f1": float(np.std(fold_best_f1, ddof=1)) if k > 1 else 0.0,
    }


if __name__ == "__main__":

    # ── K-Fold cross-validation path ──
    if args.k_folds > 1:
        all_seed_results = []

        for seed in args.seeds:
            print(f"\n{'#'*60}")
            print(f"  Starting {args.k_folds}-fold CV with seed {seed}")
            print(f"{'#'*60}")

            cv = run_kfold_for_seed(train_dataset, seed=seed, k=args.k_folds)
            all_seed_results.append(cv)

            print(f"\n  Seed {seed} CV summary: "
                  f"Mean F1 = {cv['mean_f1']:.4f} ± {cv['std_f1']:.4f} | "
                  f"Mean Best F1 = {cv['mean_best_f1']:.4f} ± {cv['std_best_f1']:.4f}")

        # Aggregate across all seeds
        global_mean_f1 = float(np.mean([r["mean_f1"] for r in all_seed_results]))
        global_mean_best_f1 = float(np.mean([r["mean_best_f1"] for r in all_seed_results]))

        all_fold_best_f1 = [f for r in all_seed_results for f in r["fold_best_f1"]]
        global_std_best_f1 = float(np.std(all_fold_best_f1, ddof=1))

        all_fold_f1 = [f for r in all_seed_results for f in r["fold_f1"]]
        global_std_f1 = float(np.std(all_fold_f1, ddof=1))

        print(f"\n{'='*60}")
        print(f"  OVERALL {args.k_folds}-FOLD CV  ({len(args.seeds)} seeds)")
        print(f"{'='*60}")
        print(f"  Mean F1 (last epoch):   {global_mean_f1:.4f} ± {global_std_f1:.4f}")
        print(f"  Mean Best F1:           {global_mean_best_f1:.4f} ± {global_std_best_f1:.4f}")
        print(f"{'='*60}")

        # Log to persistent experiment file
        _log_experiment({
            "mode": "kfold",
            "k": args.k_folds,
            "global_mean_f1": global_mean_f1,
            "global_std_f1": global_std_f1,
            "global_mean_best_f1": global_mean_best_f1,
            "global_std_best_f1": global_std_best_f1,
            "all_seed_results": all_seed_results,
        })

    # ── Standard train/test split path (with k-fold CV for early stopping) ──
    else:
        print(f"\nUsing {args.n_folds}-fold stratified CV for validation-based early stopping\n")

        seed_results = []

        for seed in args.seeds:
            print(f"\n{'='*70}")
            print(f"  Seed {seed}")
            print(f"{'='*70}")
            seed_everything(seed)

            labels = _extract_labels(train_dataset)
            skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)

            fold_val_f1s = []
            fold_test_f1s = []
            fold_best_epochs = []

            for fold_idx, (train_indices, val_indices) in enumerate(skf.split(np.arange(len(train_dataset)), labels)):
                print(f"\n--- Fold {fold_idx + 1}/{args.n_folds} "
                      f"(train: {len(train_indices)}, val: {len(val_indices)}) ---")

                fold_train = Subset(train_dataset, train_indices.tolist())
                fold_val = Subset(train_dataset, val_indices.tolist())

                fold_train_loader = DataLoader(fold_train, batch_size=args.batch_size, shuffle=True)
                fold_val_loader = DataLoader(fold_val, batch_size=args.batch_size, shuffle=False)

                val_f1, test_f1, best_epoch = train_test_initiate(
                    train_loader=fold_train_loader,
                    val_loader=fold_val_loader,
                    test_loader=test_dataloader,
                    epochs=args.epochs,
                    num_layers=args.num_layers,
                    hidden_channels=args.hidden_channels,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=seed,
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

        # ── Aggregate across seeds ──
        all_avg_val_f1 = np.mean([r['avg_val_f1'] for r in seed_results])
        all_std_val_f1 = np.std([r['avg_val_f1'] for r in seed_results])
        all_avg_test_f1 = np.mean([r['avg_test_f1'] for r in seed_results])
        all_std_test_f1 = np.std([r['avg_test_f1'] for r in seed_results])

        print(f"\n{'='*70}")
        print(f"  FINAL RESULTS ({args.n_folds}-fold CV x {len(seed_results)} seed(s))")
        print(f"{'='*70}")
        print(f"  Val  F1: {all_avg_val_f1:.4f} +/- {all_std_val_f1:.4f}")
        print(f"  Test F1: {all_avg_test_f1:.4f} +/- {all_std_test_f1:.4f}")

        # Save summary file
        path = _get_log_dir()
        summary_file = path / f'{current_time}_kfold_results.txt'
        with open(summary_file, 'w') as f:
            f.write(f"{args.n_folds}-Fold Cross-Validation Results (Baseline GIN)\n")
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

        print(f"Results saved to: {summary_file}")

        # Log to persistent experiment file
        _log_experiment({
            "mode": "standard",
            "avg_f1": all_avg_test_f1,
            "std_f1": all_std_test_f1,
            "per_seed": seed_results,
        })

# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5 --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.01 --k_folds 5   --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 16 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5   --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 16 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.01 --k_folds 5   --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 64 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5   --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 64 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.01 --k_folds 5   --last_mlp_layer --dropout 0.3

# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5 --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.01 --k_folds 5  --last_mlp_layer--dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 16 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5   --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 16 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.01 --k_folds 5 --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 64 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5   --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 64 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.01 --k_folds 5 --last_mlp_layer --dropout 0.3


# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_examples --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5    --last_mlp_layer --dropout 0.3
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_examples --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 5  --pretrain_10_percent  --last_mlp_layer --dropout 0.3

# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 0 --last_mlp_layer --dropout 0.3 --pretrain_10_percent 
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 0 --last_mlp_layer --dropout 0.3 --pretrain_10_percent 
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_examples --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 0 --last_mlp_layer --dropout 0.3 --pretrain_10_percent 


# this is running 
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_demos --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 0 --last_mlp_layer --pretrain_10_percent --patience 20
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name kicad_github --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 0 --last_mlp_layer --pretrain_10_percent --patience 20
# ./run_cpu_safe.sh main.py cpu-epyc-2 --dataset_name ltspice_examples --hidden_channels 32 --batch_size 128 --num_layers 4 --epochs 100 --lr 0.001 --k_folds 0 --last_mlp_layer --pretrain_10_percent --patience 20