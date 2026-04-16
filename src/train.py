import os

import torch
import json
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score
from src.dataset import DeepfakeDataset
from src.model import DeepfakeModel

def train():

    dataset = DeepfakeDataset("../data/processed")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = DeepfakeModel().to(device)

    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)

    epochs = 8

    # 🔥 history
    train_losses, train_accs, val_accs, val_f1s = [], [], [], []

    best_val_f1 = 0

    for epoch in range(epochs):
        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for i, (imgs, ffts, labels) in enumerate(train_loader):
            print(f"Epoch {epoch+1} | Batch {i+1}/{len(train_loader)}", flush=True)

            imgs = imgs.to(device)
            ffts = ffts.to(device)
            labels = labels.to(device)

            outputs = model(imgs, ffts).squeeze()

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total

        # 🔹 Validation
        model.eval()
        val_correct = 0
        val_total = 0
        preds_all = []
        labels_all = []

        with torch.no_grad():
            for imgs, ffts, labels in val_loader:
                imgs = imgs.to(device)
                ffts = ffts.to(device)
                labels = labels.to(device)

                outputs = model(imgs, ffts).squeeze()
                preds = (outputs > 0.5).float()

                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                preds_all.extend(preds.cpu().numpy())
                labels_all.extend(labels.cpu().numpy())

        val_acc = val_correct / val_total
        val_f1 = f1_score(labels_all, preds_all)

        # 🔥 Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), "../outputs/models/best_model.pth")
            print("🔥 Best model saved")

        # 🔥 store history
        train_losses.append(total_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        val_f1s.append(val_f1)

        print(f"\n✅ Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {total_loss:.4f}")
        print(f"Train Acc : {train_acc:.4f}")
        print(f"Val Acc   : {val_acc:.4f}")
        print(f"Val F1    : {val_f1:.4f}\n", flush=True)

    # 🔥 save history
    history = {
        "train_loss": train_losses,
        "train_acc": train_accs,
        "val_acc": val_accs,
        "val_f1": val_f1s
    }

    import json
    os.makedirs("../outputs/results", exist_ok=True)

    with open("../outputs/results/history.json", "w") as f:
        json.dump(history, f)

    print("Training complete ✅")