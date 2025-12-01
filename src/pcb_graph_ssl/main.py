import torch
import torch_geometric.data as Data
from torch.nn import Module
from typing import Callable
from datetime import datetime
from train_eval_function import train, test
from models import SimpleGIN

from torch_geometric.loader import DataLoader
from dataset import PCBDataset 
# --- Define Dataset Parameters ---
Dataset_Name = ["kicad_github", "ltspice_demos" , "ltspice_examples"]
# train_dataset =[(name , PCBDataset(name= name, split="train")) for name in Dataset_Name]
# test_dataset = [(name , PCBDataset(name= name, split="test")) for name in Dataset_Name]
name = Dataset_Name[1]
train_dataset =PCBDataset(name=  name, split="train")
test_dataset =PCBDataset(name=  name, split="test")

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=True)


in_dim=train_dataset.num_features
num_classes=train_dataset.num_classes

model = SimpleGIN(in_channels=in_dim, hidden_channels=32, num_layers=4, num_classes=num_classes)

# Print the model architecture
# print("--- Model Architecture ---")
# print(model)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, 
    step_size=50,      # lr_decay_step_size
    gamma=0.25          # lr_decay_factor
)
def train_test_initiate(train_loader: Data.DataLoader,test_loader: Data.DataLoader, epochs: int, 
          model: Module = model, optimizer: torch.optim.Optimizer = optimizer, criterion: Callable = criterion) -> float:
    model.reset_parameters()
        

    now = datetime.now()
    output_file = f"training_metric/training_results_{now.strftime('%Y%m%d_%H%M%S')}.csv"

    with open(output_file, 'w') as f:
        header = "Epoch,Train Loss,Test Loss,Test Accuracy,Test F1 Score,Test Recall,Test Precision\n"
        f.write(header)

        for epoch in range(epochs):
            train_loss = train(train_loader, model, optimizer, criterion)
            test_loss, test_accuracy, test_f1_score, test_recall_score, test_precision_score = test(test_loader, model, criterion)
            scheduler.step()

            print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, '
                  f'Test Accuracy: {test_accuracy:.4f}, Test F1 Score: {test_f1_score:.4f}, '
                  f'Test Recall: {test_recall_score:.4f}, Test Precision: {test_precision_score:.4f}')
            
            output_line = (
                f'{epoch:03d},{train_loss:.4f},{test_loss:.4f},{test_accuracy:.4f},'
                f'{test_f1_score:.4f},{test_recall_score:.4f},{test_precision_score:.4f}')

            # 3. Write to the file
            f.write(output_line + '\n')
            
    print(f"***** Training finished for {name}. Results saved to {output_file} *****") 



if __name__ == "__main__":
    train_test_initiate(train_loader=train_dataloader,test_loader=test_dataloader, epochs=255, model=model, optimizer=optimizer, criterion=criterion)
