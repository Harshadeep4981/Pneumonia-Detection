"""Train PneumoniaCNN and save the lowest-validation-loss checkpoint."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dataset import make_loaders, RESULTS_DIR, DATA_DIR, CLASS_NAMES
from model import PneumoniaCNN

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"


def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x); loss = loss_fn(logits, y)
            if training: loss.backward(); optimizer.step()
        total_loss += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); count += len(y)
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--smoke-test", action="store_true", help="Run one train/validation pass without saving final results")
    args = parser.parse_args()
    seed_everything()
    torch.set_num_threads(max(1, min(4, (torch.get_num_threads()))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_loader, val_loader, _, train_ds, val_ds, _ = make_loaders()
    labels = np.asarray(train_ds.base.labels).reshape(-1)
    counts = np.bincount(labels, minlength=2)
    weights = len(labels) / (2.0 * np.maximum(counts, 1))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "").mkdir(parents=True, exist_ok=True)
    model = PneumoniaCNN().to(device)
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Training class counts: {dict(zip(CLASS_NAMES, counts.tolist()))}")
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    if args.smoke_test:
        model.train()
        x, y = next(iter(train_loader)); x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True); loss = criterion(model(x), y); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            vx, vy = next(iter(val_loader)); logits = model(vx.to(device)); val_loss = criterion(logits, vy.to(device)).item()
        print(f"SMOKE PASS train batch loss={loss.item():.4f}; validation batch loss={val_loss:.4f}")
        return
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
    best_loss, bad_epochs = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va = run_epoch(model, val_loader, criterion, device)
        for key, value in zip(history, (tl, ta, vl, va)): history[key].append(value)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}", flush=True)
        if vl < best_loss:
            best_loss, bad_epochs = vl, 0
            torch.save({"model_state_dict": model.state_dict(), "classes": CLASS_NAMES, "seed": 42}, MODEL_DIR / "best_model.pth")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping after {epoch} epochs")
                break
    with open(RESULTS_DIR / "history.json", "w", encoding="utf-8") as f: json.dump(history, f, indent=2)
    from evaluate import plot_history
    plot_history(history, RESULTS_DIR)
    print(f"Saved best checkpoint (validation loss {best_loss:.4f}) to {MODEL_DIR / 'best_model.pth'}")


if __name__ == "__main__": main()
