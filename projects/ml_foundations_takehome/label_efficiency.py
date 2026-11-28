"""Worked example for the take-home: how many labels does each learning strategy need?

On CIFAR-10, with k labeled images per class (k = 1 ... 100), compare:
  1. pixels + logistic regression        classical ML, no feature learning
  2. small CNN trained from scratch      deep learning, supervised only
  3. DINOv2 features + k-NN              self-supervised PRE-TRAINING, no training at all
  4. DINOv2 features + linear probe      pre-training + a linear head
  5. DINOv2 full fine-tuning             pre-training + POST-TRAINING of every weight (k = 10, 100 only)

    python label_efficiency.py --out results/          # ~10 min on a laptop GPU (MPS) / Colab T4
    python label_efficiency.py --out results/ --finetune-ks ""  # skip fine-tuning
    # Low GPU memory (e.g. an 8 GB Mac)? Run one k per process; results merge into the same JSON:
    for k in 1 5 10 50 100; do python label_efficiency.py --out results/ --ks $k --finetune-ks ""; done
    python label_efficiency.py --out results/ --ks "" --finetune-ks 10,100
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from torchvision.datasets import CIFAR10

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
KS = [1, 5, 10, 50, 100]
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(root, n_test_per_class=200, pool_per_class=300, seed=0):
    """A fixed test set and a pool of training images per class to draw labeled subsets from."""
    rng = np.random.default_rng(seed)
    tr, te = CIFAR10(root, train=True, download=True), CIFAR10(root, train=False, download=True)
    ytr, yte = np.array(tr.targets), np.array(te.targets)
    pool = np.concatenate([rng.choice(np.where(ytr == c)[0], pool_per_class, replace=False) for c in range(10)])
    test = np.concatenate([rng.choice(np.where(yte == c)[0], n_test_per_class, replace=False) for c in range(10)])
    to_t = lambda a: torch.tensor(a).permute(0, 3, 1, 2).float() / 255
    return to_t(tr.data[pool]), ytr[pool], to_t(te.data[test]), yte[test]


def subset(y, k, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.where(y == c)[0], k, replace=False) for c in range(10)])


# ---------------------------------------------------------------- 1. pixels
def pixels_logreg(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr.flatten(1).numpy())
    clf = LogisticRegression(max_iter=2000, C=0.01).fit(sc.transform(Xtr.flatten(1).numpy()), ytr)
    return clf.score(sc.transform(Xte.flatten(1).numpy()), yte)


# ---------------------------------------------------------------- 2. CNN from scratch
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                           nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.f((x - 0.5) / 0.25).mean((2, 3)))


def augment(x):  # random flip + random 4-pixel shift
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, 2)
    return pad[:, :, i:i + 32, j:j + 32]


def cnn_scratch(Xtr, ytr, Xte, yte, steps=1500):
    torch.manual_seed(0)
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    X, y = Xtr.to(DEVICE), torch.tensor(ytr, device=DEVICE)
    for _ in range(steps):
        idx = torch.randint(len(X), (min(128, len(X)),), device=DEVICE)
        loss = F.cross_entropy(model(augment(X[idx])), y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    acc = accuracy(model, Xte, yte)
    del model, opt; free_gpu()
    return acc


def free_gpu():
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def accuracy(model, X, y, bs=200, prep=lambda x: x):
    model.eval()
    pred = torch.cat([model(prep(xb.to(DEVICE))).argmax(1).cpu() for xb in X.split(bs)])
    return float((pred.numpy() == y).mean())


# ---------------------------------------------------------------- 3-5. DINOv2
def dino():
    from transformers import AutoModel
    return AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE)


def prep224(x):
    return (F.interpolate(x, size=224, mode="bilinear", align_corners=False) - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def dino_features(model, X, bs=100):
    model.eval()
    out = []
    for xb in X.split(bs):
        h = model(pixel_values=prep224(xb.to(DEVICE))).last_hidden_state
        out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu())  # [CLS] + mean patch token
    return torch.cat(out).numpy()


class DinoClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone, self.head = backbone, nn.Linear(384, 10)

    def forward(self, x):
        return self.head(self.backbone(pixel_values=x).last_hidden_state[:, 0])


def dino_finetune(Xtr, ytr, Xte, yte, epochs=15):
    torch.manual_seed(0)
    model = DinoClassifier(dino()).to(DEVICE)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 1e-5},
                             {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    X, y = Xtr.to(DEVICE), torch.tensor(ytr, device=DEVICE)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X), device=DEVICE).split(32):
            loss = F.cross_entropy(model(prep224(augment(X[idx]))), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    acc = accuracy(model, Xte, yte, bs=100, prep=prep224)
    del model, opt; free_gpu()
    return acc


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ks", default=",".join(map(str, KS)), help="labels per class to run, e.g. 1,5")
    ap.add_argument("--finetune-ks", default="10,100", help='k values for full fine-tuning; "" to skip')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ks = [int(k) for k in args.ks.split(",") if k]
    ft_ks = [int(k) for k in args.finetune_ks.split(",") if k]

    # Results are merged into the JSON, so runs can be split across processes (or resumed).
    res_f = out / "label_efficiency.json"
    results = json.load(open(res_f)) if res_f.exists() else {}

    Xpool, ypool, Xte, yte = load(args.data)
    feat_f = out / "dinov2_features.npz"  # cache: feature extraction is the slow part of the frozen methods
    if feat_f.exists():
        z = np.load(feat_f); Fpool, Fte = z["pool"], z["test"]
    else:
        t0 = time.time(); backbone = dino()
        Fpool, Fte = dino_features(backbone, Xpool), dino_features(backbone, Xte)
        print(f"DINOv2 features for {len(Xpool) + len(Xte)} images: {time.time() - t0:.0f}s", flush=True)
        np.savez(feat_f, pool=Fpool, test=Fte)
        del backbone; free_gpu()
    sc = StandardScaler().fit(Fpool); Fpool, Fte = sc.transform(Fpool), sc.transform(Fte)

    methods = {
        "Pixels + logistic regression": lambda i: pixels_logreg(Xpool[i], ypool[i], Xte, yte),
        "Small CNN from scratch": lambda i: cnn_scratch(Xpool[i], ypool[i], Xte, yte),
        "DINOv2 (frozen) + k-NN": lambda i: KNeighborsClassifier(min(5, len(i) // 10), metric="cosine")
            .fit(Fpool[i], ypool[i]).score(Fte, yte),
        "DINOv2 (frozen) + linear probe": lambda i: LogisticRegression(max_iter=3000, C=0.1)
            .fit(Fpool[i], ypool[i]).score(Fte, yte),
    }
    for k in ks:
        for name, fn in methods.items():
            t0 = time.time()
            accs = [fn(subset(ypool, k, s)) for s in range(args.seeds)]
            results.setdefault(name, {})[str(k)] = (float(np.mean(accs)), float(np.std(accs)))
            print(f"k={k:3d}  {name:32s} {np.mean(accs) * 100:5.1f} ± {np.std(accs) * 100:.1f}%  ({time.time() - t0:.0f}s)", flush=True)
            json.dump(results, open(res_f, "w"), indent=1)
    for k in ft_ks:
        name = "DINOv2 full fine-tuning"
        t0 = time.time(); acc = dino_finetune(Xpool[subset(ypool, k, 0)], ypool[subset(ypool, k, 0)], Xte, yte)
        results.setdefault(name, {})[str(k)] = (acc, 0.0)
        print(f"k={k:3d}  {name:32s} {acc * 100:5.1f}%  ({time.time() - t0:.0f}s)", flush=True)
        json.dump(results, open(res_f, "w"), indent=1)

    colors = ["#52514e", "#eb6834", "#1baf7a", "#2a78d6", "#6250d6"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for (name, r), c in zip(results.items(), colors):
        ks = sorted(r, key=int); m = np.array([r[k][0] for k in ks]) * 100; s = np.array([r[k][1] for k in ks]) * 100
        ax.plot([int(k) for k in ks], m, "-o", color=c, lw=2, ms=6, label=name)
        ax.fill_between([int(k) for k in ks], m - s, m + s, color=c, alpha=0.15)
    ax.axhline(10, color="#e4e3df", ls="--"); ax.text(1.05, 11, "chance", color="#52514e", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlabel("labeled images per class (CIFAR-10)"); ax.set_ylabel("test accuracy (%)  [2,000 test images]")
    ax.set_title("Label efficiency: pre-trained features vs. learning from scratch", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e4e3df"); ax.legend(fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(out / "label_efficiency.png", dpi=150)

    lines = ["| Method | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---:|" * len(KS)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[str(k)][0] * 100:.1f}" if str(k) in r else "–" for k in KS) + " |")
    (out / "label_efficiency.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
