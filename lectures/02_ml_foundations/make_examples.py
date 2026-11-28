"""Generate the example images for Lecture 02 from real (pretrained or freshly trained) models.

  ex_cnn.jpg             hand-designed filters vs. ResNet-50's learned filters and feature maps
  ex_vit.jpg             an image as 16x16 patch tokens + ViT-B/16's learned position embeddings
  ex_generative.jpg      a VAE (8x8 digits), a diffusion model and a GAN (2-D data), trained here in ~1 min
  ex_pretext.jpg         what each self-supervised pretext task asks the network to predict
  ex_representation.jpg  t-SNE of digits: raw pixels vs. supervised vs. unsupervised features

    pip install torch torchvision transformers scikit-learn matplotlib pillow
    python make_examples.py              # all figures (~2 min on a laptop)
    python make_examples.py generative   # just one
"""
import sys
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from make_figures import AQUA, BLUE, INK, INK2, ORANGE, VIOLET

HERE = Path(__file__).parent
OUT = HERE / "figures" / "examples"
CACHE = HERE / ".cache"
OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)
torch.manual_seed(0)

plt.rcParams.update({"axes.grid": False, "axes.titlesize": 11})


def coco_image(img_id=261161):  # dog on a bench, COCO val2017, CC BY-SA 2.0 (credits in README)
    f = CACHE / f"{img_id:012d}.jpg"
    if not f.exists():
        urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{f.name}", f)
    return Image.open(f).convert("RGB")


def clean(ax, title=None):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left")


def save(fig, name, title):
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight", pil_kwargs={"quality": 85})
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- CNN
def fig_cnn():
    from torchvision.models import ResNet50_Weights, resnet50
    img = coco_image().resize((448, 300))
    gray = torch.tensor(np.asarray(img.convert("L")), dtype=torch.float32)[None, None] / 255
    kernels = {
        "Sobel x": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        "Sobel y": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        "Laplacian": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    }
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights).eval()
    x = weights.transforms()(img)[None]
    feats, h = {}, x
    with torch.no_grad():
        h = model.maxpool(model.relu(model.bn1(model.conv1(h))))
        for name in ["layer1", "layer2", "layer3", "layer4"]:
            h = getattr(model, name)(h); feats[name] = h[0]

    fig = plt.figure(figsize=(17, 7.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img); clean(ax, "Input")
    for k, (name, w) in enumerate(kernels.items()):
        out = F.conv2d(gray, torch.tensor(w, dtype=torch.float32)[None, None], padding=1)[0, 0]
        ax = fig.add_subplot(gs[0, k + 1]); ax.imshow(out.abs(), cmap="gray_r", vmax=out.abs().quantile(0.99))
        clean(ax, f"Hand-designed filter: {name}")
    w = model.conv1.weight.detach()  # 64 learned 7x7x3 filters
    w = (w - w.amin((1, 2, 3), keepdim=True)) / (w.amax((1, 2, 3), keepdim=True) - w.amin((1, 2, 3), keepdim=True))
    grid = torch.ones(3, 8 * 8, 8 * 8)
    for i in range(64):
        r, c = divmod(i, 8); grid[:, r * 8:r * 8 + 7, c * 8:c * 8 + 7] = w[i]
    ax = fig.add_subplot(gs[0, 4]); ax.imshow(grid.permute(1, 2, 0)); clean(ax, "ResNet-50 conv1: 64 learned filters")

    for k, (name, f) in enumerate(feats.items()):
        ax = fig.add_subplot(gs[1, k]); ax.imshow(f.norm(dim=0), cmap="magma")  # activation strength
        clean(ax, f"{name}: {f.shape[0]} ch, {f.shape[1]}×{f.shape[2]}")
    ax = fig.add_subplot(gs[1, 4]); ax.axis("off")
    ax.text(0, 0.9, "Maps = activation strength (norm\nover channels). Deeper layers:\n• more channels (256 → 2048)\n• coarser grid (56 → 7)\n"
            "• larger receptive field\n• more abstract features\n  (edges → textures → parts → objects)",
            va="top", fontsize=11, color=INK)
    save(fig, "ex_cnn.jpg", "CNNs: convolution filters are learned, and features get more abstract with depth")


# ---------------------------------------------------------------- ViT
def fig_vit():
    from transformers import ViTModel
    img = coco_image().resize((224, 224))
    model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k").eval()
    pos = model.embeddings.position_embeddings[0, 1:].detach()  # 196 x 768 (skip the [CLS] slot)
    pos = F.normalize(pos, dim=-1); sim = (pos @ pos.T).reshape(14, 14, 14, 14)[::2, ::2]  # every 2nd row/col

    fig = plt.figure(figsize=(17, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.3])
    ax = fig.add_subplot(gs[0]); ax.imshow(img)
    for i in range(1, 14):
        ax.axhline(i * 16, color="white", lw=0.8); ax.axvline(i * 16, color="white", lw=0.8)
    clean(ax, "224×224 image → 14×14 = 196 patches of 16×16")

    ax = fig.add_subplot(gs[1]); ax.axis("off")
    ax.set_title("Each patch becomes a token", loc="left")
    arr = np.asarray(img)
    for k, (r, c) in enumerate([(3, 8), (4, 8), (7, 7), (12, 3)]):
        ins = ax.inset_axes([0.0, 0.78 - k * 0.24, 0.18, 0.2])
        ins.imshow(arr[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]); clean(ins)
        ax.text(0.22, 0.88 - k * 0.24, f"patch ({r},{c}) → flatten 16·16·3 = 768 numbers\n"
                f"→ linear layer → token + position embedding", fontsize=9.5, va="center", color=INK)
    ax.text(0.0, -0.02, "196 tokens + [CLS] → 12 Transformer layers of\n"
            "self-attention: softmax(QKᵀ/√d)·V lets every patch\nlook at every other patch from layer 1.",
            fontsize=10, color=INK2, va="top")

    ax = fig.add_subplot(gs[2])
    big = np.ones((7 * 15, 7 * 15)) * np.nan
    for r in range(7):
        for c in range(7):
            big[r * 15:r * 15 + 14, c * 15:c * 15 + 14] = sim[r, c].numpy()
    ax.imshow(big, cmap="viridis", vmin=-0.2, vmax=1); clean(ax, "Learned position embeddings: cosine similarity\n"
                                                                "of a 7×7 subset of positions to all 196")
    save(fig, "ex_vit.jpg", "Vision Transformer: an image is a sequence of patch tokens; 2-D layout is learned")


# ---------------------------------------------------------------- generative models
class VAE(nn.Module):
    def __init__(self, z=2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 2 * z))
        self.dec = nn.Sequential(nn.Linear(z, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, -1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()  # reparameterization trick
        return self.dec(z), mu, logvar


def train_vae(X, epochs=300):
    vae = VAE(); opt = torch.optim.Adam(vae.parameters(), 2e-3)
    for _ in range(epochs):
        for xb in X[torch.randperm(len(X))].split(128):
            logits, mu, logvar = vae(xb)
            rec = F.binary_cross_entropy_with_logits(logits, xb, reduction="sum")
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum()
            opt.zero_grad(); ((rec + kl) / len(xb)).backward(); opt.step()
    return vae.eval()


def train_ddpm(data, T=100, steps=4000):
    betas = torch.linspace(1e-4, 0.05, T); abar = torch.cumprod(1 - betas, 0)
    net = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(steps):  # learn to predict the noise that was added
        x0 = data[torch.randint(len(data), (256,))]; t = torch.randint(T, (256,)); eps = torch.randn_like(x0)
        xt = abar[t, None].sqrt() * x0 + (1 - abar[t, None]).sqrt() * eps
        loss = F.mse_loss(net(torch.cat([xt, t[:, None] / T], 1)), eps)
        opt.zero_grad(); loss.backward(); opt.step()
    x, traj = torch.randn(1500, 2), {}
    with torch.no_grad():  # ancestral sampling: start from noise, denoise step by step
        for t in reversed(range(T)):
            eps = net(torch.cat([x, torch.full((len(x), 1), t / T)], 1))
            x = (x - betas[t] / (1 - abar[t]).sqrt() * eps) / (1 - betas[t]).sqrt()
            if t > 0:
                x = x + betas[t].sqrt() * torch.randn_like(x)
            if t in (T - 1, 60, 30, 0):
                traj[t] = x.clone()
    return traj


def train_gan(data, steps=3000, snaps=(100, 500, 3000)):
    G = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    D = nn.Sequential(nn.Linear(2, 128), nn.LeakyReLU(0.2), nn.Linear(128, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1))
    og, od = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.999)), torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.999))
    bce, z_fixed, out = nn.BCEWithLogitsLoss(), torch.randn(1500, 2), {}
    ones, zeros = torch.ones(256, 1), torch.zeros(256, 1)
    for step in range(1, steps + 1):
        real = data[torch.randint(len(data), (256,))]; fake = G(torch.randn(256, 2))
        d_loss = bce(D(real), ones) + bce(D(fake.detach()), zeros)  # D: tell real from fake
        od.zero_grad(); d_loss.backward(); od.step()
        g_loss = bce(D(fake), ones)  # G: fool D (non-saturating loss)
        og.zero_grad(); g_loss.backward(); og.step()
        if step in snaps:
            with torch.no_grad():
                out[step] = G(z_fixed)
    return out


def fig_generative():
    from sklearn.datasets import load_digits, make_moons
    X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16, dtype=torch.float32)
    vae = train_vae(X)
    with torch.no_grad():
        recon = torch.sigmoid(vae(X[:8])[0])
        samples = torch.sigmoid(vae.dec(torch.randn(16, 2)))
        g = torch.linspace(-2.5, 2.5, 10)
        manifold = torch.sigmoid(vae.dec(torch.stack(torch.meshgrid(g, -g, indexing="xy"), -1).reshape(-1, 2)))
    moons = torch.tensor(make_moons(4000, noise=0.06, random_state=0)[0], dtype=torch.float32)
    moons = (moons - moons.mean(0)) / moons.std(0)
    traj = train_ddpm(moons)
    gan = train_gan(moons)

    def tile(imgs, cols):
        rows = (len(imgs) + cols - 1) // cols; out = np.zeros((rows * 9, cols * 9))
        for i, im in enumerate(imgs):
            r, c = divmod(i, cols); out[r * 9:r * 9 + 8, c * 9:c * 9 + 8] = im.reshape(8, 8)
        return out

    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 1])
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(tile(torch.cat([X[:8], recon]).numpy(), 8), cmap="gray_r")
    clean(ax, "VAE: inputs (top) / reconstructions")
    ax = fig.add_subplot(gs[0, 1]); ax.imshow(tile(samples.numpy(), 8), cmap="gray_r")
    clean(ax, "VAE: NEW digits sampled from z ~ N(0, I)")
    ax = fig.add_subplot(gs[0, 2:4]); ax.imshow(tile(manifold.numpy(), 10), cmap="gray_r")
    clean(ax, "VAE: decoding a grid over the 2-D latent space")
    ax = fig.add_subplot(gs[0, 4]); ax.axis("off")
    ax.text(0, 0.95, "VAE objective (ELBO):\nmaximize  E[log p(x|z)] − KL(q(z|x) ‖ p(z))\n\n"
            "encoder → distribution over z\ndecoder → image from z\n\n"
            "Trained here on 1,797 8×8 digits\nin ~20 s on a CPU.", va="top", fontsize=10.5, color=INK)
    panels = [(None, "Training data (two moons)")] + [(t, n) for t, n in
              [(99, "Diffusion: pure noise (t = 100)"), (60, "t = 60"), (30, "t = 30"), (0, "Generated samples (t = 0)")]]
    for k, (t, name) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        pts = moons[:1500] if t is None else traj[t]
        ax.scatter(*pts.T, s=3, color=INK2 if t is None else (ORANGE if t == 0 else BLUE), alpha=0.6)
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal"); clean(ax, name)
    gan_panels = [(None, "Training data (two moons)")] + [(k, f"GAN after {k:,} steps") for k in gan]
    for k, (step, name) in enumerate(gan_panels):
        ax = fig.add_subplot(gs[2, k])
        pts = moons[:1500] if step is None else gan[step]
        ax.scatter(*pts.T, s=3, color=INK2 if step is None else VIOLET, alpha=0.6)
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal"); clean(ax, name)
    ax = fig.add_subplot(gs[2, 4]); ax.axis("off")
    ax.text(0, 0.9, "GAN objective (minimax):\nmin_G max_D  E[log D(x)] + E[log(1 − D(G(z)))]\n\n"
            "generator G: noise → sample\ndiscriminator D: real or fake?\n\n"
            "One forward pass per sample (fast),\nbut no likelihood and training can be\nunstable / drop modes.",
            va="top", fontsize=10.5, color=INK)
    save(fig, "ex_generative.jpg", "Generative models learn p(x): a VAE, a diffusion model and a GAN, trained live")


# ---------------------------------------------------------------- self-supervised pretext tasks
def fig_pretext():
    from torchvision.transforms import v2 as T
    torch.manual_seed(1); rng = np.random.default_rng(1)
    img = coco_image().resize((300, 200))
    sq = img.crop((50, 0, 250, 200)).resize((198, 198))
    a = np.asarray(sq)

    rot = sq.rotate(90)
    tiles = [a[r * 66:(r + 1) * 66, c * 66:(c + 1) * 66] for r in range(3) for c in range(3)]
    perm = rng.permutation(9); jig = np.ones((3 * 70, 3 * 70, 3), np.uint8) * 255
    for i, p in enumerate(perm):
        r, c = divmod(i, 3); jig[r * 70:r * 70 + 66, c * 70:c * 70 + 66] = tiles[p]
    gray = sq.convert("L")
    hole = a.copy(); hole[66:132, 66:132] = 128
    mae = a.copy(); keep = rng.random((14, 14)) > 0.75
    for i in range(14):
        for j in range(14):
            if not keep[i, j]:
                mae[i * 14:(i + 1) * 14, j * 14:(j + 1) * 14] = 128
    aug = T.Compose([T.RandomResizedCrop(198, scale=(0.25, 0.8)), T.RandomHorizontalFlip(),
                     T.ColorJitter(0.6, 0.6, 0.6, 0.15), T.RandomGrayscale(0.3), T.GaussianBlur(9, (0.1, 2.0))])
    v1, v2 = aug(sq), aug(sq)

    panels = [
        (sq, "Input image\n(no label)"),
        (rot, "① Rotation (RotNet, 2018)\nQ: rotated 0 / 90 / 180 / 270°?"),
        (jig, "① Jigsaw (2016)\nQ: which permutation of 9 tiles?"),
        (gray, "① Colorization (2016)\nQ: predict the color channels"),
        (hole, "② Inpainting (Context Encoder, 2016)\nQ: fill in the missing center"),
        (mae, "② Masked autoencoder (MAE, 2022)\nQ: reconstruct 75% hidden patches"),
        (v1, "③ View 1 of the image\ncrop, flip, color jitter, blur"),
        (v2, "③ View 2 of the SAME image\nQ: embed both close, others far"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 9.6))
    for ax, (im, title) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im is gray else None); clean(ax, title)
    fig.text(0.01, -0.03, "① transformation prediction    ② reconstruction / masked modeling    "
             "③ joint embedding: contrastive (SimCLR, MoCo) or self-distillation (BYOL, DINO)",
             fontsize=11, fontweight="bold", color=BLUE)
    save(fig, "ex_pretext.jpg", "Self-supervised learning: invent a task whose labels come from the data itself")


# ---------------------------------------------------------------- representations
def fig_representation():
    from sklearn.datasets import load_digits
    from sklearn.manifold import TSNE
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    X, y = load_digits(return_X_y=True); Xt = torch.tensor(X / 16, dtype=torch.float32)

    # Unsupervised: an autoencoder never sees the labels.
    ae = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 16))
    dec = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 64))
    opt = torch.optim.Adam([*ae.parameters(), *dec.parameters()], 2e-3)
    for _ in range(300):
        for xb in Xt[torch.randperm(len(Xt))].split(128):
            loss = F.mse_loss(dec(ae(xb)), xb); opt.zero_grad(); loss.backward(); opt.step()
    # Supervised: an MLP classifier, using its last hidden layer as the representation.
    body = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 16), nn.ReLU()); head = nn.Linear(16, 10)
    yt = torch.tensor(y); opt = torch.optim.Adam([*body.parameters(), *head.parameters()], 2e-3)
    for _ in range(100):
        for idx in torch.randperm(len(Xt)).split(128):
            loss = F.cross_entropy(head(body(Xt[idx])), yt[idx]); opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        reps = {"Raw pixels (64-D)": X, "Autoencoder code (16-D, no labels)": ae(Xt).numpy(),
                "Supervised MLP hidden layer (16-D)": body(Xt).numpy()}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    cmap = plt.get_cmap("tab10")
    for ax, (name, R) in zip(axes, reps.items()):
        Z = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(R)
        knn = cross_val_score(KNeighborsClassifier(5), R, y, cv=5).mean()
        ax.scatter(*Z.T, c=[cmap(l) for l in y], s=5, alpha=0.8)
        for k in range(10):
            cx, cy = np.median(Z[y == k], 0)
            ax.text(cx, cy, str(k), fontsize=13, fontweight="bold", ha="center", va="center", color="white",
                    bbox=dict(facecolor=INK, alpha=0.55, edgecolor="none", pad=1.2))
        clean(ax, f"{name}\n5-NN accuracy {knn * 100:.1f}%")
    note = ("Note: the supervised MLP was trained on all digits, so its k-NN score is optimistic; "
            "the take-home asks you to redo this with a proper held-out split.")
    fig.text(0.01, -0.01, note, fontsize=9.5, color=INK2)
    save(fig, "ex_representation.jpg", "Representation learning: a good feature space makes the task easy")


FIGURES = {"cnn": fig_cnn, "vit": fig_vit, "generative": fig_generative, "pretext": fig_pretext,
           "representation": fig_representation}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
