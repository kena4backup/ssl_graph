"""
Plot k-fold cross-validation training curves and summary charts.

Works with CSV logs produced by any of the three training scripts:
  - GraphCL_Automated/finetune/main_finetune.py
  - GraphMAE/finetune/main_finetune.py
  - GraphCL/main.py

Usage
-----
    python plot_kfold.py <directory_with_csvs> [--timestamp <YYYYMMDD_HHMMSS>] [--out <output_dir>]

Examples
--------
    # Plot all CSVs in the GraphCL_Automated saved dir for ltspice_demos
    python plot_kfold.py GraphCL_Automated/saved10Percentlog/ltspice_demos/ --timestamp 20260301_075116

    # Plot and save figures to a custom folder
    python plot_kfold.py GraphCL/training_saved/ --timestamp 20260301_231809 --out plots/
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Colours & style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#f8f8f8',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'font.size': 10,
})
FOLD_COLOURS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']


# ── CSV parsing ──────────────────────────────────────────────────────────────

def _parse_csv(path: Path) -> pd.DataFrame | None:
    """Read one fold CSV, skipping the pretrained-model-path first line and
    any trailing 'Test Evaluation' block.  Returns a DataFrame or None."""
    lines = path.read_text().splitlines()
    if not lines:
        return None

    # Find the header line (starts with "Epoch,")
    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("Epoch,"):
            header_idx = i
            break
    if header_idx is None:
        return None

    header = lines[header_idx].strip().split(',')

    data_lines = []
    for line in lines[header_idx + 1:]:
        line = line.strip()
        if not line or not line[0].isdigit():
            break  # stop at blank line or "Test Evaluation" block
        data_lines.append(line.split(','))

    if not data_lines:
        return None

    df = pd.DataFrame(data_lines, columns=header)
    # Convert all columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def _extract_seed_fold(name: str):
    """Extract (seed, fold) from a filename like '..._236_fold2_...'."""
    m = re.search(r'_(\d+)_fold(\d+)_', name)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


# ── Plotting helpers ─────────────────────────────────────────────────────────

def plot_training_curves(grouped: dict, out_dir: Path, timestamp: str):
    """One figure per seed: Val F1 and Train Loss across folds vs. epoch.

    grouped: {seed: [(fold_idx, DataFrame), ...]}
    """
    seeds = sorted(grouped.keys())

    for seed in seeds:
        folds = sorted(grouped[seed], key=lambda x: x[0])
        n_folds = len(folds)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Seed {seed}  —  {n_folds}-fold training curves', fontsize=13)

        ax_f1, ax_loss = axes

        for fold_idx, df in folds:
            colour = FOLD_COLOURS[fold_idx % len(FOLD_COLOURS)]

            # --- Val F1 ---
            # Try multiple column name variants
            f1_col = None
            for candidate in ['Val F1', 'Val F1 Score']:
                if candidate in df.columns:
                    f1_col = candidate
                    break
            if f1_col and f1_col in df.columns:
                epochs = df['Epoch'].values
                val_f1 = df[f1_col].values
                ax_f1.plot(epochs, val_f1, label=f'Fold {fold_idx}',
                           color=colour, linewidth=1.5, alpha=0.85)
                # Mark best epoch
                best_idx = np.nanargmax(val_f1)
                ax_f1.scatter(epochs[best_idx], val_f1[best_idx],
                              color=colour, s=60, zorder=5, edgecolors='black', linewidths=0.5)

            # --- Train Loss ---
            if 'Train Loss' in df.columns:
                ax_loss.plot(epochs, df['Train Loss'].values, label=f'Fold {fold_idx}',
                             color=colour, linewidth=1.5, alpha=0.85)

        ax_f1.set_xlabel('Epoch')
        ax_f1.set_ylabel('Val F1')
        ax_f1.set_title('Validation F1 (dots = best epoch)')
        ax_f1.legend(fontsize=8)

        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Train Loss')
        ax_loss.set_title('Training Loss')
        ax_loss.legend(fontsize=8)

        plt.tight_layout()
        fname = out_dir / f'{timestamp}_seed{seed}_training_curves.png'
        fig.savefig(fname, dpi=150, bbox_inches='tight')
        print(f"Saved: {fname}")
        plt.close(fig)


def plot_summary_bars(grouped: dict, out_dir: Path, timestamp: str):
    """Bar chart: per-fold best Val F1 grouped by seed, with mean±std annotation."""
    seeds = sorted(grouped.keys())

    fig, ax = plt.subplots(figsize=(max(8, len(seeds) * 2.5), 5))

    all_seed_means = []
    x_offset = 0
    tick_positions = []
    tick_labels = []

    for seed in seeds:
        folds = sorted(grouped[seed], key=lambda x: x[0])
        best_val_f1s = []
        for fold_idx, df in folds:
            f1_col = None
            for candidate in ['Val F1', 'Val F1 Score']:
                if candidate in df.columns:
                    f1_col = candidate
                    break
            if f1_col:
                best_val_f1s.append(df[f1_col].max())
            else:
                best_val_f1s.append(0)

        n = len(best_val_f1s)
        xs = np.arange(n) + x_offset
        colours = [FOLD_COLOURS[i % len(FOLD_COLOURS)] for i in range(n)]
        ax.bar(xs, best_val_f1s, color=colours, edgecolor='black', linewidth=0.5, width=0.7)

        mean_f1 = np.mean(best_val_f1s)
        std_f1 = np.std(best_val_f1s)
        all_seed_means.append(mean_f1)
        ax.hlines(mean_f1, xs[0] - 0.4, xs[-1] + 0.4,
                  colors='red', linewidth=1.5, linestyles='--')
        ax.text(np.mean(xs), mean_f1 + 0.01,
                f'{mean_f1:.3f}±{std_f1:.3f}', ha='center', fontsize=8, color='red')

        mid = np.mean(xs)
        tick_positions.append(mid)
        tick_labels.append(f'Seed {seed}')

        x_offset += n + 1  # gap between seeds

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel('Best Val F1')
    ax.set_title(f'Per-fold Best Val F1 by Seed  (overall mean: {np.mean(all_seed_means):.4f})')
    plt.tight_layout()

    fname = out_dir / f'{timestamp}_summary_val_f1_bars.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Saved: {fname}")
    plt.close(fig)


def plot_val_vs_test_summary(grouped: dict, out_dir: Path, timestamp: str):
    """Grouped bar chart: Val F1 mean vs Test F1 mean per seed (if test data available in CSV)."""
    seeds = sorted(grouped.keys())

    seed_val_means = []
    seed_val_stds = []
    seed_test_means = []
    seed_test_stds = []
    has_test = False

    for seed in seeds:
        folds = sorted(grouped[seed], key=lambda x: x[0])
        val_f1s = []
        test_f1s = []

        for fold_idx, df in folds:
            f1_col = None
            for candidate in ['Val F1', 'Val F1 Score']:
                if candidate in df.columns:
                    f1_col = candidate
                    break
            if f1_col:
                val_f1s.append(df[f1_col].max())

            # Check for test F1 in the CSV's trailing block
            csv_path = df.attrs.get('source_path')
            if csv_path:
                text = Path(csv_path).read_text()
                m = re.search(r'Test F1:\s*([\d.]+)', text)
                if m:
                    test_f1s.append(float(m.group(1)))
                    has_test = True

        seed_val_means.append(np.mean(val_f1s))
        seed_val_stds.append(np.std(val_f1s))
        if test_f1s:
            seed_test_means.append(np.mean(test_f1s))
            seed_test_stds.append(np.std(test_f1s))

    if not has_test or len(seed_test_means) != len(seeds):
        return  # no test data found, skip this plot

    x = np.arange(len(seeds))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(7, len(seeds) * 2), 5))
    ax.bar(x - width / 2, seed_val_means, width, yerr=seed_val_stds,
           label='Val F1', color='#4c72b0', edgecolor='black', linewidth=0.5, capsize=4)
    ax.bar(x + width / 2, seed_test_means, width, yerr=seed_test_stds,
           label='Test F1', color='#dd8452', edgecolor='black', linewidth=0.5, capsize=4)

    ax.set_xticks(x)
    ax.set_xticklabels([f'Seed {s}' for s in seeds])
    ax.set_ylabel('F1 Score')
    ax.set_title('Val F1 vs Test F1 per Seed (mean ± std across folds)')
    ax.legend()

    # Add overall mean annotation
    overall_val = np.mean(seed_val_means)
    overall_test = np.mean(seed_test_means)
    ax.text(0.98, 0.02,
            f'Overall Val: {overall_val:.4f}\nOverall Test: {overall_test:.4f}',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    fname = out_dir / f'{timestamp}_val_vs_test_f1.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Saved: {fname}")
    plt.close(fig)


def plot_all_folds_overlay(grouped: dict, out_dir: Path, timestamp: str):
    """Single figure: Val F1 curves for ALL folds across ALL seeds overlaid,
    with a highlighted mean ± std band."""
    fig, ax = plt.subplots(figsize=(10, 5))

    all_curves = []
    max_len = 0

    for seed in sorted(grouped.keys()):
        for fold_idx, df in grouped[seed]:
            f1_col = None
            for candidate in ['Val F1', 'Val F1 Score']:
                if candidate in df.columns:
                    f1_col = candidate
                    break
            if f1_col:
                vals = df[f1_col].values
                all_curves.append(vals)
                max_len = max(max_len, len(vals))
                ax.plot(vals, alpha=0.2, color='steelblue', linewidth=0.8)

    # Compute mean ± std (pad shorter curves with NaN)
    if all_curves:
        padded = np.full((len(all_curves), max_len), np.nan)
        for i, curve in enumerate(all_curves):
            padded[i, :len(curve)] = curve

        mean_curve = np.nanmean(padded, axis=0)
        std_curve = np.nanstd(padded, axis=0)
        epochs = np.arange(max_len)

        ax.plot(epochs, mean_curve, color='darkblue', linewidth=2, label='Mean')
        ax.fill_between(epochs, mean_curve - std_curve, mean_curve + std_curve,
                        alpha=0.2, color='steelblue', label='±1 std')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Val F1')
    ax.set_title(f'Val F1 — all {len(all_curves)} fold runs  (mean ± std)')
    ax.legend()
    plt.tight_layout()

    fname = out_dir / f'{timestamp}_all_folds_overlay.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Saved: {fname}")
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Plot k-fold training results")
    parser.add_argument('csv_dir', type=str,
                        help='Directory containing the per-fold CSV files')
    parser.add_argument('--timestamp', type=str, default=None,
                        help='Filter CSVs by this timestamp prefix (e.g. 20260301_075116)')
    parser.add_argument('--out', type=str, default=None,
                        help='Output directory for plots (default: csv_dir/plots/)')
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir)
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {csv_dir}")

    # Find all CSV files with _fold in the name
    pattern = f"{args.timestamp}_*_fold*_*.csv" if args.timestamp else "*_fold*_*.csv"
    csv_files = sorted(csv_dir.glob(pattern))

    if not csv_files:
        print(f"No CSV files matching '{pattern}' found in {csv_dir}")
        print(f"Available CSVs: {list(csv_dir.glob('*.csv'))[:10]}")
        return

    print(f"Found {len(csv_files)} CSV files")

    # Parse and group by seed
    grouped = {}  # {seed: [(fold_idx, DataFrame), ...]}
    for csv_path in csv_files:
        seed, fold = _extract_seed_fold(csv_path.name)
        if seed is None:
            print(f"  Skipping (can't parse seed/fold): {csv_path.name}")
            continue

        df = _parse_csv(csv_path)
        if df is None or df.empty:
            print(f"  Skipping (empty/unparseable): {csv_path.name}")
            continue

        df.attrs['source_path'] = str(csv_path)
        grouped.setdefault(seed, []).append((fold, df))
        print(f"  Loaded: seed={seed}, fold={fold}, epochs={len(df)}  ({csv_path.name})")

    if not grouped:
        print("No valid data found.")
        return

    # Output directory
    out_dir = Path(args.out) if args.out else csv_dir / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = args.timestamp or "kfold"

    # Generate plots
    print(f"\nGenerating plots in {out_dir} ...")
    plot_training_curves(grouped, out_dir, ts)
    plot_summary_bars(grouped, out_dir, ts)
    plot_val_vs_test_summary(grouped, out_dir, ts)
    plot_all_folds_overlay(grouped, out_dir, ts)
    print("Done!")


if __name__ == '__main__':
    main()


# GraphCL_Automated — point to the directory with the fold CSVs
# python src/pcb_graph_ssl/plot_kfold.py \
#   src/pcb_graph_ssl/GraphCL_Automated/saved10Percentlog/ltspice_examples/ \
#   --timestamp 20260301_203235

# # GraphMAE
# python src/pcb_graph_ssl/plot_kfold.py \
#   src/pcb_graph_ssl/GraphMAE/saved10Percent/ltspice_demos/ \
#   --timestamp 20260301_185707

# # GraphCL baseline
# python src/pcb_graph_ssl/plot_kfold.py \
#   src/pcb_graph_ssl/GraphCL/training_saved/ \
#   --timestamp 20260228_151000

# # Custom output directory
# python src/pcb_graph_ssl/plot_kfold.py <csv_dir> --timestamp <ts> --out plots/