from collections import defaultdict
from pathlib import Path


def resolve_model_path(raw_path: str) -> str:
    p = Path(raw_path)
    
    # 1) direct / expanded
    cand = p.expanduser()
    if cand.exists():
        print('1')
        return str(cand)

    # 2) Strip leading '/' if path is absolute but doesn't exist (repo-relative path)
    search_path = raw_path
    if raw_path.startswith('/'):
        search_path = raw_path.lstrip('/')

    # 3) Try relative to current working directory
    attempt = Path.cwd().joinpath(search_path)
    if attempt.exists():
        print('3')
        return str(attempt)

    # 4) Try from src/pcb_graph_ssl/ directory (common structure)
    attempt = Path.cwd().parent.joinpath('src', 'pcb_graph_ssl', search_path)
    if attempt.exists():
        print('4')
        return str(attempt)

    # 5) Try from src/ directory
    attempt = Path.cwd().parent.joinpath('src', search_path)
    if attempt.exists():
        print('5')
        return str(attempt)

    # 6) relative to this file's repository (try several parent levels)
    this_file = Path(__file__).resolve()
    for up in range(1, 6):
        base = this_file.parents[up]
        attempt = base.joinpath(search_path)
        if attempt.exists():
            print('6')
            return str(attempt)

    # 7) if path contains 'pcb_graph_ssl' prefix, try stripping leading components
    parts = search_path.split(os.path.sep)
    if 'pcb_graph_ssl' in parts:
        idx = parts.index('pcb_graph_ssl')
        stripped = os.path.sep.join(parts[idx + 1 :])
        for up in range(1, 6):
            base = this_file.parents[up]
            attempt = base.joinpath(stripped)
            if attempt.exists():
                print('7')
                return str(attempt)

    # Not found — return the original (so load_model will raise FileNotFoundError with its path)
    return raw_path

def kena (a :str):
    print(a.name)

file = 'saved_pre_and_finetune/ltspice_demos_drop_nodes_mask_nodes/20251215_030501_236_0.3_0.3_255_32_0.01_encoder_model.pt'

resolved_path = resolve_model_path(file)
file_dir = Path(resolved_path)
files_by_seed = defaultdict(list)

time_date, time_clock = file_dir.name.split('_')[0] , file_dir.name.split('_')[1]
time_stamp = f"{time_date}_{time_clock}"
dataset_name = f"{file_dir.parent.name.split('_')[0]}_{file_dir.parent.name.split('_')[1]}"

print(f'dataset_name: {dataset_name}  time_stamp: {time_stamp}')
for file_path in file_dir.parent.glob(f"{time_stamp}_*_encoder_model.pt"):
    parts = file_path.name.split('_')
    if len(parts) > 2:
        seed = parts[2]
        files_by_seed[seed].append(file_path.name)
        print(f"Found file for seed {seed}: {file_path.name}")
        kena(file_path)
print("Grouped files by seed:")
sorted_items = sorted(files_by_seed.items(), key=lambda item: int(item[0]))
with open(file_dir.with_name(f"{time_stamp}_file_groups_by_seed.txt"), 'w') as f:
    f.write("Files Grouped by Seed:\n")
    f.write("="*30 + "\n")
    for seed, files in sorted_items:
        file_list_str = ", ".join(files) 
        f.write(f"Seed {seed}: {file_list_str}\n")
print(f"File groups saved to: {file_dir.with_name(f'{time_stamp}_file_groups_by_seed.txt')}")
print("Seeds found:")
print(sorted_items)


# Print all groups
# for seed, files in files_by_seed.items():
#     print(f"Seed {seed}: {len(files)} files found")
