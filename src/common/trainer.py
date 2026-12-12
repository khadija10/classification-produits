"""Boucle d'entraînement PyTorch commune aux modèles B1 (images) et B2 (texte).

- perte : entropie croisée pondérée par classe + lissage des étiquettes ;
- optimiseur AdamW avec deux taux d'apprentissage (corps pré-entraîné / tête de classification) ;
- warmup linéaire puis décroissance cosinus ; précision mixte sur GPU ; écrêtage du gradient ;
- sélection du meilleur epoch sur le F1 pondéré de validation, arrêt anticipé (patience).
"""
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score


def param_groups(model, head_names, lr_backbone, lr_head, weight_decay):
    groups = {"bb_d": [], "bb_nd": [], "hd_d": [], "hd_nd": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = any(h in n for h in head_names)
        nd = p.ndim == 1 or n.endswith(".bias")
        groups[("hd" if head else "bb") + ("_nd" if nd else "_d")].append(p)
    assert groups["hd_d"], f"tête introuvable parmi {head_names}"
    return [
        {"params": groups["bb_d"], "lr": lr_backbone, "weight_decay": weight_decay},
        {"params": groups["bb_nd"], "lr": lr_backbone, "weight_decay": 0.0},
        {"params": groups["hd_d"], "lr": lr_head, "weight_decay": weight_decay},
        {"params": groups["hd_nd"], "lr": lr_head, "weight_decay": 0.0},
    ]


def cosine_with_warmup(optimizer, warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


@torch.no_grad()
def predict(model, loader, forward, device, amp):
    model.eval()
    logits, labels = [], []
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out, y = forward(model, batch, device)
        logits.append(out.float().cpu())
        labels.append(y.cpu())
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def fit(model, train_loader, val_loader, forward, *, device, epochs, patience, lr_backbone, lr_head,
        head_names, weight_decay, warmup_ratio, class_weights, label_smoothing, grad_clip, amp, ckpt_path, log=print):
    """Entraîne le modèle ; sauvegarde le meilleur état dans ckpt_path ; renvoie l'historique (DataFrame)."""
    model.to(device)
    opt = torch.optim.AdamW(param_groups(model, head_names, lr_backbone, lr_head, weight_decay))
    total = epochs * len(train_loader)
    sched = cosine_with_warmup(opt, int(warmup_ratio * total), total)
    w = torch.tensor(class_weights, dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    best, bad, hist = -1.0, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for step, batch in enumerate(train_loader):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out, y = forward(model, batch, device)
                loss = loss_fn(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
            if step % 100 == 0:
                log(f"  ep {ep} step {step}/{len(train_loader)} loss {loss.item():.4f}")
        vlog, vy = predict(model, val_loader, forward, device, amp)
        vloss = float(torch.nn.functional.cross_entropy(torch.tensor(vlog), torch.tensor(vy)))
        vpred = vlog.argmax(1)
        row = {"epoch": ep, "train_loss": tot / n, "val_loss": vloss,
               "val_f1_weighted": f1_score(vy, vpred, average="weighted"),
               "val_accuracy": accuracy_score(vy, vpred), "seconds": round(time.time() - t0, 1)}
        hist.append(row)
        log(f"epoch {ep} | train_loss {row['train_loss']:.4f} | val_loss {vloss:.4f} | "
            f"val_f1w {row['val_f1_weighted']:.4f} | val_acc {row['val_accuracy']:.4f} | {row['seconds']}s")
        if row["val_f1_weighted"] > best:
            best, bad = row["val_f1_weighted"], 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= patience:
                log(f"arrêt anticipé à l'epoch {ep} (meilleur F1 val = {best:.4f})")
                break
    del opt, sched, scaler                       # libère les états de l'optimiseur avant le rechargement
    model.load_state_dict(torch.load(ckpt_path, map_location=device, mmap=True))
    return pd.DataFrame(hist)


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def plot_history(hist, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", label="entraînement (pondérée, lissée)")
    axes[0].plot(hist["epoch"], hist["val_loss"], marker="o", label="validation (non pondérée)")
    axes[0].set_title("Perte", loc="left", fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].plot(hist["epoch"], hist["val_f1_weighted"], marker="o", label="F1 pondéré")
    axes[1].plot(hist["epoch"], hist["val_accuracy"], marker="o", label="accuracy")
    axes[1].set_title("Validation", loc="left", fontsize=10)
    axes[1].legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
