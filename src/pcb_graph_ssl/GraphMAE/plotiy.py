import re
import matplotlib.pyplot as plt

def plot_training_logs(log_text):
    # Regular expression to find metrics in each epoch block
    epoch_pattern = re.compile(
        r"Epoch: (\d+), Train Loss: ([\d.]+), Test Loss: ([\d.]+), Test Accuracy: ([\d.]+)"
    )
    
    epochs, train_loss, test_loss, test_acc = [], [], [], []

    # Find all matches in the provided text
    matches = epoch_pattern.findall(log_text)
        
    
    for m in matches:
        epochs.append(int(m[0]))
        train_loss.append(float(m[1]))
        test_loss.append(float(m[2]))
        test_acc.append(float(m[3]))
        print(f"Epoch: {m[0]}, Train Loss: {m[1]}, Test Loss: {m[2]}, Test Accuracy: {m[3]}")
        if int(m[0]) == 249:
            break

    # Create the plot
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot Losses on the left Y-axis
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.plot(epochs, train_loss, label='Train Loss', color='tab:blue', linestyle='--')
    ax1.plot(epochs, test_loss, label='Test Loss', color='tab:red')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.grid(True, alpha=0.3)

    # Plot Accuracy on a second Y-axis (right)
    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy', color='tab:green')
    ax2.plot(epochs, test_acc, label='Test Accuracy', color='tab:green', linewidth=2)
    ax2.tick_params(axis='y', labelcolor='tab:green')

    plt.title('Model Training Performance')
    fig.tight_layout()
    
    # Adding a combined legend
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)

    plt.show()

# Example usage with your data:
# log_data = """ ... copy-paste your logs here ... """
# plot_training_logs(log_data)
log_data = "finetune_1411194.out"
with open(log_data, 'r') as f:
    log_text = f.read()
plot_training_logs(log_text)