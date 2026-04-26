import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

sys.path.insert(0, os.path.abspath("src"))

from src.model import LOBTransformer
from src.data_loader import LOBDataModule

EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        lob = batch["lob"].to(device)
        ts = batch["timestamps"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(lob, ts)

        loss = criterion(logits, labels)

        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{(correct / total) * 100:.1f}%"})

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            lob = batch["lob"].to(device)
            ts = batch["timestamps"].to(device)
            labels = batch["label"].to(device)

            logits, _, _ = model(lob, ts)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    print(f"Запуск обучения на устройстве: {DEVICE}")

    print("Генерация данных (30,000 шагов)...")
    dm = LOBDataModule(num_steps=30000, seq_len=64, lob_depth=10, batch_size=BATCH_SIZE)
    train_loader, val_loader, test_loader = dm.get_loaders()
    print(f"Батчей: Train={len(train_loader)}, Val={len(val_loader)}, Test={len(test_loader)}")

    model = LOBTransformer(
        lob_depth=10,
        d_model=128,
        num_heads=4,
        num_layers=4,
        num_regimes=4
    ).to(DEVICE)

    class_counts = dm.df['regime'].value_counts().sort_index().values
    total_samples = class_counts.sum()
    weights = total_samples / (len(class_counts) * class_counts)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

    print(f"Веса классов для Loss-функции: {weights.round(2)}")

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)

    total_steps = EPOCHS * len(train_loader)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    best_val_acc = 0.0

    print("\nСтарт обучения...")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, criterion, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"LR: {current_lr:.2e} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:.1f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc * 100:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_lob_transformer.pth")

    print("\nОбучение завершено!")
    print(f"Лучшая точность на валидации: {best_val_acc * 100:.1f}%")


if __name__ == "__main__":
    main()
