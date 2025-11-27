from pcb_graph_ssl.dataset import PCBDataset

def main():

    names = ["kicad_github", "ltspice_demos", "ltspice_examples"]
    for i, name in enumerate(names):
        train_dataset = PCBDataset(name=name, split="train", force_reload=i==0)
        print(train_dataset)
        test_dataset = PCBDataset(name=name, split="test")
        print(test_dataset)
    
if __name__ == "__main__":
    main()