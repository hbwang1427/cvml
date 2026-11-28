# Lecture 02 — Machine Learning & Deep Learning Foundations

**Duration:** 60 minutes · **Format:** lecture + discussion · **Hands-on:** [Take-home — From scratch to pre-trained](../../projects/ml_foundations_takehome/README.md)

> **Big idea.** Every model in Lecture 01, from CLIP to SAM to a robot policy, is a choice of **data**, a
> **model**, a **loss** and an **optimizer**. This lecture goes through those choices in detail: the losses
> that define "good", the classical **discriminative** and **generative** models, the **self-supervised**
> tricks that turn unlabeled images into a training signal, and the two-phase recipe behind foundation
> models: **pre-training** to learn general representations, then **post-training** to adapt and align them.
> All plots and images come from small experiments you can rerun on a laptop.

---

## Agenda

| Time | Block | Key question |
|------|-------|--------------|
| 0–8 | 1. The learning problem and loss functions | What exactly are we minimizing, and why that loss? |
| 8–14 | 2. Statistical learning | Why do models that fit training data fail on new data, and why do huge networks not? |
| 14–21 | 3. Discriminative models | How do the classical classifiers differ, and what does a deep classifier add? |
| 21–30 | 4. Generative models | How do we learn p(x) and sample from it? |
| 30–39 | 5. Self-supervised learning | How do we get a training signal from unlabeled images? |
| 39–46 | 6. Deep architectures: MLP, CNN, Transformer | What do the building blocks of foundation models look like? |
| 46–52 | 7. Pre-training | What does pre-training actually give us, and how is it done? |
| 52–59 | 8. Post-training | How is a base model turned into a specialist or an assistant? |
| 59–60 | 9. Summary + take-home | |

---

## 1. The learning problem and loss functions (8 min)

A learning system picks parameters $\theta$ of a model $f_\theta$ by minimizing an average loss on training data
(**empirical risk minimization**), usually with a regularizer $\Omega$:

$$
\hat\theta = \arg\min_\theta \; \frac{1}{n}\sum_{i=1}^n \ell\big(f_\theta(x_i), y_i\big) \;+\; \lambda\, \Omega(\theta)
$$

```mermaid
flowchart LR
  D[Data x] --> M["Model f_θ"]
  M --> P[Prediction]
  P --> L[Loss ℓ]
  Y["Target y, or a signal made from x, or a reward"] --> L
  L -- "gradient ∇θ" --> O["Optimizer (SGD, AdamW)"]
  O -- "update θ" --> M
```

Where the target comes from defines the **learning paradigm**: human labels (supervised), the data itself
(unsupervised, §4, and self-supervised, §5), or a reward from acting (reinforcement learning, §8).

**Losses come from probability.** Minimizing a loss is usually *maximum likelihood* under a noise model:
Gaussian noise $y = f(x) + \varepsilon$ gives squared error; Laplace noise gives absolute error; a categorical
output $p_\theta(y \mid x) = \mathrm{softmax}(f_\theta(x))_y$ gives cross-entropy $-\log p_\theta(y \mid x)$.
Adding a Gaussian prior on $\theta$ (MAP estimation) gives weight decay.

### A loss-function catalogue

| Task | Loss | Formula | Where you meet it |
|---|---|---|---|
| Regression | Squared error (MSE) | $(y - \hat y)^2$ | depth estimation, diffusion noise prediction |
| | Absolute error / Huber (smooth L1) | $\lvert y - \hat y\rvert$; quadratic near 0, linear beyond δ | bounding-box regression (Faster R-CNN), robust to outliers |
| Classification | Cross-entropy | $-\sum_k y_k \log p_k$, with $p = \mathrm{softmax}(z)$ | every classifier, next-token prediction |
| | Label smoothing | cross-entropy with target $(1-\epsilon)\,y + \epsilon/K$ | ViT / ImageNet training; reduces over-confidence |
| | Focal loss | $-(1 - p_t)^\gamma \log p_t$ | dense detection (RetinaNet), many easy negatives |
| | Hinge | $\max(0,\, 1 - y\,f(x))$ | SVM |
| Segmentation / detection | Dice | $1 - \dfrac{2\lvert P \cap G\rvert}{\lvert P\rvert + \lvert G\rvert}$ | medical segmentation (class imbalance) |
| | IoU / GIoU | $1 - \mathrm{IoU}(B, \hat B)$ (+ enclosing-box penalty) | box regression in DETR, YOLO |
| Metric learning | Triplet | $\max(0,\, d(a,p) - d(a,n) + m)$ | face recognition, retrieval |
| | Contrastive (InfoNCE) | $-\log \dfrac{e^{s(z_i, z_j)/\tau}}{\sum_{k \ne i} e^{s(z_i, z_k)/\tau}}$ | SimCLR, MoCo, CLIP (§5) |
| Generative | Negative log-likelihood | $-\sum_t \log p_\theta(x_t \mid x_{<t})$ | GPT, PixelCNN, VLM text output |
| | ELBO | $-\mathbb{E}_q[\log p(x \mid z)] + \mathrm{KL}(q(z \mid x)\,\Vert\, p(z))$ | VAE (§4) |
| | Adversarial | $\log D(x) + \log(1 - D(G(z)))$ | GAN (§4) |
| | Denoising | $\lVert \varepsilon - \varepsilon_\theta(x_t, t)\rVert^2$ | diffusion (§4) |
| Transfer | Distillation | $\tau^2\,\mathrm{KL}\big(p_{\text{teacher}}^{(\tau)} \,\Vert\, p_{\text{student}}^{(\tau)}\big)$ | small models from big ones, DINO (§5) |
| Preferences / RL | Bradley–Terry, DPO, policy gradient | see §8 | RLHF, DPO, GRPO |

![Loss functions](figures/08_losses.png)

*Left: the 0–1 loss (what we care about) is not differentiable, so classifiers minimize smooth upper bounds
of it. Hinge stops caring once the margin exceeds 1, logistic never quite does, and exponential punishes
mistakes hardest (and so is sensitive to label noise). Squared loss even penalizes being "too right".
Right: Huber behaves like MSE for small errors and like MAE for outliers.*

---

## 2. Statistical learning (6 min)

For squared error the expected test error splits into three parts:

$$
\mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\mathrm{Var}\big[\hat f(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible noise}}
$$

![Under- and overfitting](figures/01_fit_regimes.png)

*Fifteen noisy points from a sine curve. Degree 1 underfits (high bias); degree 12 passes through every point
and swings wildly between them (high variance). Training error always falls; test error forms a U.*

![Double descent](figures/02_double_descent.png)

*Past the point where parameters equal samples, test error **falls again** (Belkin et al., 2019). Among the
many functions that fit the data exactly, the minimum-norm one, which gradient descent also prefers, is smooth.
This is part of why networks with far more parameters than training images still generalize.*

**Regularization toolbox:** weight decay (L2), early stopping, dropout, data augmentation, label smoothing,
and the strongest one of all, **more data or a pre-trained starting point**. Always select models on a
validation set and report once on a test set you never tuned on.

---

## 3. Discriminative models (7 min)

A discriminative model learns $p(y \mid x)$ or a decision boundary directly.

| Model | Hypothesis | Loss / training | Inductive bias, typical use |
|---|---|---|---|
| Linear regression | $\hat y = w^\top x + b$ | MSE; closed form $w = (X^\top X)^{-1} X^\top y$ | linear trends; the base of probes |
| Logistic / softmax regression | $p(y = k \mid x) = \mathrm{softmax}(Wx + b)_k$ | cross-entropy; convex, gradient $= (p - y)\,x^\top$ | linear boundary; **the linear probe** |
| Support vector machine | $\mathrm{sign}(w^\top \phi(x) + b)$ | hinge + $\lVert w\rVert^2$: maximize the margin | kernel $K(x, x') = \phi(x)^\top\phi(x')$ gives curved boundaries |
| k-nearest neighbours | majority vote of the k closest training points | no training; needs a good distance | evaluates embeddings (k-NN probe) |
| Decision tree | axis-aligned if–then splits | greedy splits that reduce Gini impurity or entropy | interpretable; high variance |
| Random forest | average of many de-correlated trees | bagging + random feature subsets | **reduces variance** |
| Gradient boosting (XGBoost) | sum of small trees, each fit to the current residuals | gradient descent in function space | **reduces bias**; best on tabular data |
| Neural network | logistic regression on *learned* features $h_\theta(x)$ | cross-entropy, SGD / AdamW | learns the representation itself |

![Classifier zoo](figures/09_classifier_zoo.png)

*The same 300 training points, eight models. Logistic regression draws a straight line, and Naive Bayes a nearly straight one. Trees cut the plane into axis-aligned boxes. SVM, k-NN and the MLP follow the curved moons. On this
easy 2-D problem several models tie around 88%. With images, the deciding factor becomes the **features**,
which is why the rest of the lecture is about learning them.*

**Key link to deep learning:** a deep classifier is a feature extractor $h_\theta$ followed by softmax
regression. Freezing $h_\theta$ and retraining only the last layer is the **linear probe** used in Lectures 01
and 03 and in the take-home.

---

## 4. Generative models (9 min)

A generative model learns the data distribution, $p(x)$ or $p(x \mid y)\,p(y)$, so it can **sample** new data,
score how likely an input is, and fill in missing parts.

### 4a. Classical generative models

| Model | Assumption | Fit by |
|---|---|---|
| Naive Bayes | features independent given the class: $p(x \mid y) = \prod_j p(x_j \mid y)$ | counting / per-feature MLE |
| Gaussian discriminant analysis (LDA / QDA) | $p(x \mid y) = \mathcal{N}(\mu_y, \Sigma)$ (shared → linear boundary) or $\Sigma_y$ (→ quadratic) | class means and covariances |
| Gaussian mixture model (GMM) | $p(x) = \sum_k \pi_k \mathcal{N}(x; \mu_k, \Sigma_k)$, cluster unknown | **EM**: E-step soft-assigns points, M-step re-fits each Gaussian |
| Hidden Markov model | hidden states with Markov transitions emit observations | EM (Baum–Welch); Viterbi decoding |

**k-means is "hard" EM** for a GMM with equal spherical covariances: assign each point to its nearest centre,
then move each centre to its points' mean.

![Discriminative vs generative](figures/03_disc_vs_gen.png)

*Left: logistic regression learns only the boundary. Middle: a Gaussian model of each class gives a curved
boundary **and** a density you can sample from. Right: on real data Naive Bayes plateaus after about 40
examples while logistic regression keeps improving. Theory (Ng & Jordan, 2001) says the generative model
reaches its asymptote faster, but that asymptote is worse when its assumptions are wrong.*

![Unsupervised learning](figures/04_unsupervised.png)

*k-means never sees a label, yet its 10 clusters recover most digit classes (adjusted Rand index 0.67), and
its centroids are prototype digits.*

### 4b. Deep generative models

| Family | Training objective | Sampling | Exact likelihood? | Examples |
|---|---|---|---|---|
| **Autoregressive** | $\log p(x) = \sum_t \log p_\theta(x_t \mid x_{<t})$ (next-token cross-entropy) | one token at a time (slow) | yes | PixelCNN, GPT, VQ-VAE + Transformer, VAR |
| **VAE** | maximize the ELBO: $\mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - \mathrm{KL}(q_\phi(z \mid x)\,\Vert\, p(z))$; reparameterize $z = \mu + \sigma \odot \varepsilon$ | decode $z \sim \mathcal{N}(0, I)$ (fast) | lower bound | VAE, VQ-VAE; the latent space of Stable Diffusion |
| **GAN** | $\min_G \max_D \; \mathbb{E}[\log D(x)] + \mathbb{E}[\log(1 - D(G(z)))]$ | one forward pass (fast) | no | StyleGAN, BigGAN |
| **Normalizing flow** | $\log p(x) = \log p(z) + \log \lvert \det \partial f / \partial x \rvert$, $f$ invertible | invert $f$ (fast) | yes | RealNVP, Glow |
| **Diffusion** | add noise $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon$; learn $\min \lVert \varepsilon - \varepsilon_\theta(x_t, t)\rVert^2$ | many denoising steps (slow; distillation helps) | lower bound | DDPM, Stable Diffusion, DiT, Sora |
| **Flow matching** | regress the velocity on the straight path $x_t = (1 - t)\,x_0 + t\,\varepsilon$: $\min \lVert v_\theta(x_t, t) - (\varepsilon - x_0)\rVert^2$ | integrate an ODE (fewer steps) | via ODE | Stable Diffusion 3, FLUX |

**Conditioning and guidance.** Text-to-image models condition on a text embedding $c$. *Classifier-free
guidance* trains with $c$ randomly dropped, then samples with
$\tilde\varepsilon = (1 + w)\,\varepsilon_\theta(x_t, c) - w\,\varepsilon_\theta(x_t, \varnothing)$, trading diversity for prompt fidelity.

![Generative models trained live](figures/examples/ex_generative.jpg)

*All three models were trained in this script in about a minute on a CPU. Top: a VAE with a 2-D latent space
reconstructs digits, samples new ones, and arranges digit identity smoothly in latent space. Middle: diffusion
turns Gaussian noise into the two-moons distribution. Bottom: a GAN starts by covering a thin line (a classic
early-training failure) and only later spreads over both moons.*

**The trade-off triangle:** GANs are fast and sharp but unstable and can drop modes; VAEs are stable and fast
but blurry; diffusion and autoregressive models are stable with high quality and diversity, but slow to sample.

---

## 5. Self-supervised learning (9 min)

**Idea:** invent a task whose "labels" come from the data itself, train on billions of unlabeled images,
then keep the encoder. There are five families.

![Pretext tasks](figures/examples/ex_pretext.jpg)

| Family | Method (year) | What the network predicts | Key detail |
|---|---|---|---|
| **① Transformation prediction** | Relative patch position (2015), Jigsaw (2016), Rotation / RotNet (2018) | which transformation was applied | to solve it the network must recognize objects and their usual orientation |
| | Colorization (2016) | color channels from a grayscale image | learns that grass is green and sky is blue: semantics |
| **② Reconstruction / masked modeling** | Denoising autoencoder, Context Encoder (2016) | the clean image, or a missing region | early versions learned low-level texture |
| | BEiT (2021), **MAE** (2022), SimMIM | discrete tokens or pixels of masked patches | MAE masks **75%**; the encoder sees only visible patches (3× faster); loss only on masked patches |
| | I-JEPA (2023), V-JEPA 2 (2025) | **embeddings** of masked regions, not pixels | ignores unpredictable pixel detail |
| **③ Contrastive** | **SimCLR** (2020) | which of the 2N views is my other augmented view (InfoNCE) | strong augmentation (crop + color jitter matter most), projection head, batch 4096, τ ≈ 0.1 |
| | **MoCo** (2020) | same, against a queue of 65,536 past keys | key encoder updated by EMA $\theta_k \leftarrow m\,\theta_k + (1 - m)\,\theta_q$, m = 0.999; small batches work |
| | CLIP (2021) | which caption matches which image | the text is the "other view" (Lecture 01) |
| **④ Self-distillation (no negatives)** | BYOL (2020), SimSiam (2021) | the target network's embedding of another view | collapse avoided by asymmetry: predictor head + stop-gradient / EMA target |
| | **DINO** (2021), **DINOv2** (2023), DINOv3 (2025) | the teacher's softmax over K prototypes for another crop | EMA teacher, **centering + sharpening**, multi-crop (2 global + several local crops); DINOv2 adds iBOT masked tokens |
| **⑤ Redundancy reduction** | Barlow Twins (2021), VICReg (2022) | make the two views' embeddings agree **and** decorrelate dimensions | Barlow: cross-correlation → identity; VICReg: variance + invariance + covariance terms |

**The collapse problem.** "Embed two views of an image close together" has a trivial solution: output the same
vector for every image. Each family escapes it differently: **negatives** (③), **asymmetry** with a
stop-gradient or EMA teacher (④), **centering** (DINO), or an explicit **variance term** (⑤).

**Augmentations define the invariances.** Whatever you randomize, the representation learns to *ignore*.
Heavy color jitter makes features colour-blind (bad for telling flower species apart); random crops teach
"part ↔ whole" consistency.

![SSL pretext experiment](figures/10_ssl_pretext.png)

*A real experiment: the same small CNN is pre-trained on unlabeled 8×8 digits with different pretext tasks,
then frozen and linear-probed. Three lessons. (1) **Rotation prediction is worse than random weights** here: a
rotated 6 looks like a 9, so the pretext task fights the downstream task. (2) On tiny, clean images raw pixels
are already strong; the best pretext tasks (reconstruction, inpainting) only match them. (3) Self-supervision pays off at **scale and on real photos**: on
CIFAR-10 with one label per class, DINOv2 features score 66% vs 16% for pixels (see the worked example in §9).*

![Representations](figures/examples/ex_representation.jpg)

*t-SNE of the same digits in three feature spaces. A supervised network pulls classes into tight clusters; an
autoencoder trained without labels keeps most of the structure in 16 dimensions.*

---

## 6. Deep architectures: MLP, CNN, Transformer (7 min)

- **MLP:** $h_{l+1} = \sigma(W_l h_l + b_l)$ with ReLU or GELU. **Backpropagation** applies the chain rule from the
  loss backward and costs about 2× a forward pass.
- **Training recipe:** AdamW, learning-rate warm-up then cosine decay, weight decay, normalization
  (BatchNorm in CNNs, LayerNorm in Transformers), residual connections $x + F(x)$ so gradients reach 100+ layers.

![Optimizers](figures/06_optimizers.png)

*On a valley 100× steeper in one direction, SGD must take tiny steps and crawls; momentum accumulates speed
along the valley, and Adam rescales each coordinate by its gradient history.*

**CNNs** bake in three image priors: **locality** (small kernels), **weight sharing** (translation
equivariance, few parameters) and **hierarchy** (pooling grows the receptive field). LeNet → AlexNet → VGG →
**ResNet** → ConvNeXt.

![CNN filters and feature maps](figures/examples/ex_cnn.jpg)

*ResNet-50's 64 learned first-layer filters rediscover edge, color-blob and frequency detectors; deeper stages
trade spatial resolution (56 → 7) for channels (256 → 2048).*

**Transformers** let every token attend to every other token:
$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}(QK^\top / \sqrt{d})\,V$ with $Q = XW_Q$, $K = XW_K$, $V = XW_V$. A block is
`x + MHA(LN(x))` then `x + MLP(LN(x))`. The **ViT** turns an image into 16×16-patch tokens.

![ViT tokens and position embeddings](figures/examples/ex_vit.jpg)

*ViT-B/16 was never told that patches form a grid, yet its learned position embeddings recover rows and columns.*

| | CNN | Vision Transformer |
|---|---|---|
| Built-in prior | locality, translation equivariance | almost none; global attention from layer 1 |
| Data appetite | good from ~1M labeled images | needs ~100M+ images, strong augmentation or pre-training |
| Compute | linear in pixels | quadratic in tokens |
| Why it matters now | efficient, robust on small data | scales best; one architecture for text, images, audio, actions |

---

## 7. Pre-training (6 min)

### What pre-training does

1. **Learns general-purpose representations.** Features that separate objects, parts, materials and layout,
   reusable across tasks; this is why a linear probe or k-NN on frozen features works.
2. **Provides a prior / a good initialization.** Fine-tuning starts in a region of weight space that already
   encodes visual structure, so it needs far fewer labels (worked example, §9) and is more robust to shift.
3. **Compresses knowledge.** LLMs store facts and grammar; vision models store object categories, geometry and
   texture statistics; CLIP stores the link between both.
4. **Amortizes cost.** Train once for millions of GPU-hours, adapt many times for minutes each.
5. **Unlocks abilities that appear with scale:** zero-shot classification, in-context learning, promptable
   segmentation.

### Ways to pre-train

| Supervision | Objective | Data scale | Models | Strongest for |
|---|---|---|---|---|
| Labels | classification cross-entropy | ImageNet-21k (14M), JFT-300M / 3B | BiT, ViT | classification transfer |
| Weak labels | predict hashtags | 3.5B Instagram images | WSL (Mahajan et al. 2018) | scale without annotation cost |
| Language | image–text contrastive (InfoNCE / sigmoid) | 400M – 10B pairs | CLIP, SigLIP 2 | zero-shot, VLM image encoders |
| None (self-supervised) | self-distillation, masked modeling | 142M – 1.7B curated images | DINOv2/v3, MAE | dense tasks (segmentation, depth), medical images |
| Generative: next token | autoregressive cross-entropy | trillions of tokens | GPT, Llama, Qwen | language, reasoning, the LLM inside a VLM |
| Generative: denoising | diffusion / flow matching | billions of image–text pairs | Stable Diffusion, FLUX | image and video generation |

**Ingredients beyond the loss.** *Data curation* matters as much as model size: deduplication, filtering
(DataComp), and balancing concepts (DINOv2 retrieves images similar to curated sets). The training recipe uses
large batches, AdamW, warm-up + cosine decay, bf16 mixed precision, and data / tensor / pipeline parallelism
across thousands of GPUs. **Scaling laws** predict the result before training:

![Scaling laws](figures/07_scaling_laws.png)

*Left: the published Chinchilla fit $L(N, D) = E + A/N^{\alpha} + B/D^{\beta}$ with compute $C \approx 6ND$. For each budget
there is an optimal model size. Right: GPT-3-era models were under-trained; ~20 tokens per parameter is
compute-optimal, and recent models are deliberately over-trained (Llama 3 8B: ~1,900 tokens per parameter)
because small models are cheaper to serve.*

---

## 8. Post-training (7 min)

### What post-training does

- **Specializes:** adds a task head or adapts to a new domain (X-ray, driving cameras, satellite images).
- **Changes behaviour and format:** follow instructions, answer in JSON, output boxes as text, refuse unsafe requests.
- **Aligns with preferences:** helpful, honest, harmless, as judged by people or by rules.
- **Elicits latent abilities** rather than adding knowledge: LIMA (2023) aligned a base LLM with only 1,000
  curated examples, and RL on verifiable rewards draws out step-by-step reasoning.
- **Risks:** catastrophic forgetting, overfitting a small dataset, and *reward hacking* (the model exploits the reward signal).

```mermaid
flowchart LR
  B["Pre-trained base model"] --> T["Task adaptation<br/>linear probe · LoRA · fine-tune"]
  T --> S1[Specialist: medical, driving, ...]
  B --> SFT["SFT / instruction tuning<br/>demonstrations"]
  SFT --> P["Preference tuning<br/>reward model + PPO (RLHF), or DPO"]
  P --> R["RL with verifiable rewards<br/>GRPO: math, code, box IoU"]
  R --> A[Assistant / VLM]
```

### 8a. Task adaptation (vision)

| Method | Trainable params (ViT-B/16, 10 classes) | Notes |
|---|---:|---|
| Zero-shot (CLIP prompt) | 0 | no labels at all |
| Linear probe | 7.7 K (0.01%) | features frozen; best with very few labels |
| Prompt tuning / VPT | ~40 K – 0.5 M | learn extra input tokens (first layer only, or every layer) |
| LoRA, rank 8 on Q and V | 0.3 M (0.3%) | $W + BA$, $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times d}$; merge into W after training, no inference cost |
| Adapters | ~0.5 – 5% | small bottleneck MLPs inserted in each block |
| Fine-tune last block | 7.1 M (8%) | partial fine-tuning |
| Full fine-tuning | 86 M (100%) | most data and the largest domain shift; risks forgetting |

Good practice: **LP-FT**, first train a linear probe and then fine-tune everything with a small learning rate, so
a random head does not distort pre-trained features (Kumar et al., 2022). Use **continued pre-training** on
unlabeled in-domain images when the shift is large, and **distillation** to compress a big model into a small one.

### 8b. Supervised fine-tuning (SFT, instruction tuning)

Cross-entropy on curated (prompt, response) pairs, with the loss computed **only on response tokens**:
$\mathcal{L}_{\text{SFT}} = -\sum_{t \in \text{response}} \log \pi_\theta(y_t \mid x, y_{<t})$.
For VLMs, LLaVA uses two stages: (1) train only the projector on ~558K image–caption pairs, with the vision
encoder and LLM frozen; (2) train projector + LLM on ~665K visual instruction-following conversations.

### 8c. Learning from preferences

1. **Reward model** (Bradley–Terry): people pick the better of two responses $y_w \succ y_l$;
   $\mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)$.
2. **RLHF with PPO:** $\max_\pi \; \mathbb{E}_{y \sim \pi}\big[r_\phi(x, y)\big] - \beta\, \mathrm{KL}\big(\pi \,\Vert\, \pi_{\text{ref}}\big)$.
   The KL term keeps the model near its SFT starting point and limits reward hacking.
3. **DPO** skips the reward model and the RL loop:
   $\mathcal{L}_{\text{DPO}} = -\log \sigma\Big(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big)$.

### 8d. Reinforcement learning, from bandits to GRPO

RL has no correct answer to copy, only a reward for what the model did. The **policy gradient** increases the
probability of actions that beat a baseline $b$:
$\nabla_\theta J = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a \mid s)\,(R - b)\big]$. For an LLM or VLM, the "action" is the whole response.

![Bandit exploration](figures/05_rl_bandit.png)

*Exploration vs exploitation on the 10-armed bandit (Sutton & Barto, Ch. 2): a purely greedy agent locks in
on its first lucky arm and picks the best arm only ~35% of the time; with 10% exploration it reaches ~80%.
Sampling several diverse responses per prompt plays the same role in RL for language models.*

**GRPO** (DeepSeekMath, 2024), the core of **RL with verifiable rewards**: sample G responses per prompt, score
each with a rule (is the answer correct? does the code pass the tests? what is the IoU of the predicted box?),
and use the **group-relative advantage** $A_i = (r_i - \mathrm{mean}(r)) / \mathrm{std}(r)$ as the baseline, so no
separate value network is needed. Add a PPO-style clipped update and a KL penalty to the reference model.

---

## 9. Summary + take-home (1 min)

1. A loss is a modelling assumption; most losses are maximum likelihood under some noise model.
2. Bias–variance explains small models; over-parameterized networks add double descent.
3. Discriminative models draw boundaries; a deep classifier is logistic regression on learned features.
4. Generative models learn p(x): autoregressive, VAE, GAN, flow, diffusion and flow matching trade quality, speed and likelihood.
5. Self-supervised learning creates labels from data; pretext tasks and augmentations decide what is learned, and collapse must be prevented.
6. Pre-training buys general representations and a strong prior; post-training (adaptation, SFT, preferences, RL) specializes and aligns them.

### Take-home: From scratch to pre-trained (6 hours)

Full spec: [projects/ml_foundations_takehome](../../projects/ml_foundations_takehome/README.md).

| Q | Section | Experiment |
|---|---|---|
| Q1 | §1–2 Losses, statistical learning | Bias–variance and double descent; does ridge regularization remove the peak? |
| Q2 | §3–4 Discriminative vs generative | Learning curves for Naive Bayes, QDA, logistic regression; sample digits from a Gaussian class model |
| Q3 | §6 Architectures | MLP vs CNN vs tiny ViT from scratch on CIFAR-10; SGD vs AdamW |
| Q4 | §5 Self-supervised learning | Extend the pretext-task experiment: add augmentations, SimCLR temperature, a held-out evaluation |
| Q5 | §7–8 Pre-/post-training | Label efficiency: scratch vs DINOv2 k-NN / linear probe / LoRA / fine-tuning (worked example) |
| Q6 | §8 RL | ε-greedy vs UCB vs policy gradient on a bandit; map REINFORCE onto RLHF / GRPO |

#### Worked example (Q5): how many labels does each strategy need?

| Labeled images per class | 1 | 5 | 10 | 50 | 100 |
|---|---:|---:|---:|---:|---:|
| Pixels + logistic regression | 16.0 | 21.6 | 23.5 | 27.2 | 29.8 |
| Small CNN from scratch | 17.6 | 25.6* | – | – | – |
| DINOv2 (frozen) + k-NN | 66.2 | 79.6* | – | – | – |
| DINOv2 (frozen) + linear probe | 63.0 | 83.4* | – | – | – |
| DINOv2 full fine-tuning | – | – | – | – | – |

CIFAR-10 test accuracy (%) on 2,000 test images, mean of 2 seeds (*3 seeds, from an earlier run).
**Partial run:** an 8 GB laptop ran out of GPU memory before finishing; "–" cells are still to be
filled. Reproduce or complete it with `python label_efficiency.py --out results/` (~10 min on a Colab T4).

Even this partial table shows the main point: with **one** label per class, frozen self-supervised
features (66%) beat a CNN trained from scratch (18%) and raw pixels (16%) by about 4×. Pixels with
100 labels per class (30%) are still far below DINOv2 with one.

---

## Further reading (by section)

**§1–2 Losses and statistical learning**
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., Ch. 2, 7, 10
- Belkin et al., *Reconciling modern machine learning practice and the bias–variance trade-off*, PNAS 2019
- Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017 · Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015

**§3 Discriminative models**
- Cortes & Vapnik, *Support-Vector Networks*, 1995 · Breiman, *Random Forests*, 2001
- Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*, 2001 · Chen & Guestrin, *XGBoost*, KDD 2016

**§4 Generative models**
- Ng & Jordan, *On Discriminative vs. Generative Classifiers*, NeurIPS 2001 · Bishop, *Pattern Recognition and Machine Learning*, Ch. 9 (EM)
- Kingma & Welling, *VAE*, ICLR 2014 · Goodfellow et al., *GAN*, NeurIPS 2014 · Dinh et al., *RealNVP*, ICLR 2017
- van den Oord et al., *PixelCNN*, 2016 · Ho et al., *DDPM*, NeurIPS 2020 · Ho & Salimans, *Classifier-Free Guidance*, 2022
- Lipman et al., *Flow Matching*, ICLR 2023

**§5 Self-supervised learning**
- Doersch et al., *Context Prediction*, ICCV 2015 · Noroozi & Favaro, *Jigsaw*, ECCV 2016 · Zhang et al., *Colorization*, ECCV 2016
- Pathak et al., *Context Encoders*, CVPR 2016 · Gidaris et al., *RotNet*, ICLR 2018
- Chen et al., *SimCLR*, ICML 2020 · He et al., *MoCo*, CVPR 2020 · Grill et al., *BYOL*, NeurIPS 2020
- Caron et al., *DINO*, ICCV 2021 · Zbontar et al., *Barlow Twins*, ICML 2021 · Bardes et al., *VICReg*, ICLR 2022
- Bao et al., *BEiT*, ICLR 2022 · He et al., *MAE*, CVPR 2022 · Assran et al., *I-JEPA*, CVPR 2023 · Oquab et al., *DINOv2*, TMLR 2024
- Balestriero et al., *A Cookbook of Self-Supervised Learning*, 2023

**§6 Architectures**
- S. Prince, *Understanding Deep Learning* (2023), Ch. 7, 10, 12 · He et al., *ResNet*, CVPR 2016
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 · Dosovitskiy et al., *ViT*, ICLR 2021 · Loshchilov & Hutter, *AdamW*, ICLR 2019

**§7 Pre-training**
- Mahajan et al., *Exploring the Limits of Weakly Supervised Pretraining*, ECCV 2018 · Radford et al., *CLIP*, ICML 2021
- Kaplan et al., *Scaling Laws*, 2020 · Hoffmann et al., *Chinchilla*, NeurIPS 2022 · Gadre et al., *DataComp*, NeurIPS 2023

**§8 Post-training**
- Kumar et al., *Fine-Tuning can Distort Pretrained Features (LP-FT)*, ICLR 2022 · Hu et al., *LoRA*, ICLR 2022
- Houlsby et al., *Adapters*, ICML 2019 · Jia et al., *Visual Prompt Tuning*, ECCV 2022 · Liu et al., *LLaVA*, NeurIPS 2023
- Ouyang et al., *InstructGPT*, NeurIPS 2022 · Schulman et al., *PPO*, 2017 · Rafailov et al., *DPO*, NeurIPS 2023
- Zhou et al., *LIMA: Less Is More for Alignment*, NeurIPS 2023 · Shao et al., *DeepSeekMath (GRPO)*, 2024
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., Ch. 2 and 13

---

### About the figures

- [`make_figures.py`](make_figures.py) computes every plot: synthetic data, scikit-learn's digits, moons and
  breast-cancer datasets, small CNNs pre-trained on CPU for the self-supervised comparison, and the published
  Chinchilla fit. `python make_figures.py` (~1 min) or `python make_figures.py ssl_pretext` for one figure.
- [`make_examples.py`](make_examples.py) produces the example images: ResNet-50 (torchvision, ImageNet weights),
  ViT-B/16 (`google/vit-base-patch16-224-in21k`), and a VAE, diffusion model, GAN, autoencoder and MLP trained in
  the script (~1 min on a CPU).
- Dog photo: COCO val2017 / Flickr, [CC BY-SA 2.0](http://farm9.staticflickr.com/8325/8113006533_a2d7ac54d0_z.jpg).
- Parameter counts in §8a are computed for ViT-B/16 with a 10-class head; the VPT and adapter ranges depend on configuration.
