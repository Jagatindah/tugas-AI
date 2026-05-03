"""
train.py - Script Pelatihan CNN dengan Hyperparameter Tuning
Fitur: Learning Rate Scheduler, Early Stopping, Data Augmentation
Dataset: CIFAR-10
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import get_model, CIFAR10_CLASSES


# ── Konfigurasi Default ───────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "model_type"    : "optimized",      # 'optimized' atau 'resnet'
    "num_classes"   : 10,
    "batch_size"    : 128,
    "epochs"        : 50,
    "lr"            : 0.001,
    "weight_decay"  : 1e-4,
    "dropout_rate"  : 0.3,
    "base_filters"  : 64,
    "optimizer"     : "adam",           # 'adam', 'sgd', 'adamw'
    "scheduler"     : "cosine",         # 'cosine', 'step', 'plateau'
    "patience"      : 10,               # Early stopping patience
    "data_dir"      : "./data",
    "save_dir"      : "./checkpoints",
}


# ── Data Augmentation & Preprocessing ────────────────────────────────────────
def get_transforms(augment=True):
    """Mendapatkan transformasi data dengan augmentasi"""
    
    # Normalisasi CIFAR-10 (mean & std dari dataset)
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std =[0.2023, 0.1994, 0.2010]
    )
    
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                                   saturation=0.2, hue=0.1),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])
    
    return train_transform, val_transform


# ── Dataset Loading ───────────────────────────────────────────────────────────
def get_dataloaders(config):
    """Memuat dataset CIFAR-10"""
    train_tf, val_tf = get_transforms(augment=True)
    
    train_set = torchvision.datasets.CIFAR10(
        root=config["data_dir"], train=True, download=False, transform=train_tf
    )
    val_set = torchvision.datasets.CIFAR10(
        root=config["data_dir"], train=False, download=True, transform=val_tf
    )
    
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"],
        shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=config["batch_size"],
        shuffle=False, num_workers=2, pin_memory=True
    )
    
    print(f"[Dataset] Train: {len(train_set):,} | Val: {len(val_set):,} sampel")
    return train_loader, val_loader


# ── Optimizer & Scheduler ─────────────────────────────────────────────────────
def get_optimizer(model, config):
    """Membuat optimizer berdasarkan konfigurasi"""
    params = model.parameters()
    lr = config["lr"]
    wd = config["weight_decay"]
    
    if config["optimizer"] == "adam":
        return optim.Adam(params, lr=lr, weight_decay=wd)
    elif config["optimizer"] == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=wd)
    elif config["optimizer"] == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9, 
                          weight_decay=wd, nesterov=True)
    else:
        raise ValueError(f"Optimizer '{config['optimizer']}' tidak dikenal.")


def get_scheduler(optimizer, config, steps_per_epoch):
    """Membuat learning rate scheduler"""
    total_steps = config["epochs"] * steps_per_epoch
    
    if config["scheduler"] == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"], eta_min=1e-6
        )
    elif config["scheduler"] == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    elif config["scheduler"] == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, verbose=True
        )
    elif config["scheduler"] == "warmup_cosine":
        return optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config["lr"],
            total_steps=total_steps, pct_start=0.1
        )


# ── Training Loop ─────────────────────────────────────────────────────────────
class EarlyStopping:
    """Early Stopping untuk mencegah overfitting"""
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_acc = 0.0
        self.should_stop = False
        
    def __call__(self, val_acc):
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """Satu epoch pelatihan"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        if scaler:  # Mixed precision training
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    
    return total_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluasi model pada validation set"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    
    return total_loss / total, 100. * correct / total


# ── Main Training Function ────────────────────────────────────────────────────
def train(config=None):
    """Fungsi pelatihan utama"""
    if config is None:
        config = DEFAULT_CONFIG.copy()
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Menggunakan: {device}")
    
    # Buat direktori
    os.makedirs(config["save_dir"], exist_ok=True)
    os.makedirs(config["data_dir"], exist_ok=True)
    
    # Dataset & DataLoader
    train_loader, val_loader = get_dataloaders(config)
    
    # Model
    model = get_model(
        config["model_type"], 
        config["num_classes"],
        config["dropout_rate"],
        config.get("base_filters", 64)
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {config['model_type'].upper()} | Parameter: {total_params:,}")
    
    # Loss, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config, len(train_loader))
    early_stopping = EarlyStopping(patience=config["patience"])
    
    # Mixed precision scaler (GPU only)
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    
    # ── Training Loop ─────────────────────────────────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_acc = 0.0
    start_time = time.time()
    
    print(f"\n{'='*65}")
    print(f"{'Epoch':^6} {'Train Loss':^12} {'Train Acc':^12} {'Val Loss':^12} {'Val Acc':^12} {'LR':^10}")
    print(f"{'='*65}")
    
    for epoch in range(1, config["epochs"] + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        v_loss, v_acc = evaluate(model, val_loader, criterion, device)
        
        # Scheduler step
        current_lr = optimizer.param_groups[0]['lr']
        if config["scheduler"] == "plateau":
            scheduler.step(v_acc)
        elif config["scheduler"] not in ("warmup_cosine",):
            scheduler.step()
        
        # Log
        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)
        history["lr"].append(current_lr)
        
        print(f"{epoch:^6} {t_loss:^12.4f} {t_acc:^11.2f}% {v_loss:^12.4f} {v_acc:^11.2f}% {current_lr:^10.6f}")
        
        # Simpan model terbaik
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': v_acc,
                'config': config,
            }, os.path.join(config["save_dir"], "best_model.pth"))
            print(f"  ✓ Model terbaik disimpan (Val Acc: {best_acc:.2f}%)")
        
        # Early stopping
        if early_stopping(v_acc):
            print(f"\n[Early Stopping] Berhenti pada epoch {epoch}")
            break
    
    elapsed = time.time() - start_time
    print(f"\n{'='*65}")
    print(f"[Selesai] Waktu: {elapsed/60:.1f} menit | Best Val Acc: {best_acc:.2f}%")
    
    # Simpan history
    with open(os.path.join(config["save_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    return model, history, best_acc


# ── Hyperparameter Tuning (Grid Search Manual) ────────────────────────────────
def hyperparameter_search():
    """
    Grid search sederhana untuk hyperparameter tuning.
    Untuk produksi, gunakan Optuna atau Ray Tune.
    """
    search_space = {
        "lr"          : [0.001, 0.003, 0.0005],
        "dropout_rate": [0.2, 0.3, 0.4],
        "base_filters": [32, 64],
        "optimizer"   : ["adam", "adamw"],
    }
    
    results = []
    trial_num = 0
    
    for lr in search_space["lr"]:
        for dr in search_space["dropout_rate"]:
            for bf in search_space["base_filters"]:
                for opt in search_space["optimizer"]:
                    trial_num += 1
                    config = DEFAULT_CONFIG.copy()
                    config.update({
                        "lr": lr,
                        "dropout_rate": dr,
                        "base_filters": bf,
                        "optimizer": opt,
                        "epochs": 20,   # Epoch lebih sedikit untuk tuning
                        "patience": 5,
                        "save_dir": f"./checkpoints/trial_{trial_num}"
                    })
                    
                    print(f"\n[Trial {trial_num}] lr={lr}, dropout={dr}, filters={bf}, opt={opt}")
                    _, history, best_acc = train(config)
                    
                    results.append({
                        "trial": trial_num,
                        "lr": lr,
                        "dropout_rate": dr,
                        "base_filters": bf,
                        "optimizer": opt,
                        "best_val_acc": best_acc
                    })
    
    # Cetak hasil
    print("\n[HASIL HYPERPARAMETER SEARCH]")
    results.sort(key=lambda x: x["best_val_acc"], reverse=True)
    for r in results[:5]:
        print(f"  Trial {r['trial']:2d}: lr={r['lr']}, dr={r['dropout_rate']}, "
              f"filters={r['base_filters']}, opt={r['optimizer']} → {r['best_val_acc']:.2f}%")
    
    return results[0]  # Return konfigurasi terbaik


if __name__ == "__main__":
    import sys
    
    if "--tune" in sys.argv:
        print("[Mode] Hyperparameter Tuning")
        best_config = hyperparameter_search()
        print(f"\n[Best Config] {best_config}")
    else:
        print("[Mode] Training Standard")
        train(DEFAULT_CONFIG.copy())
