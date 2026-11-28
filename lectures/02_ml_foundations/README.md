# Lecture 02 — Machine Learning & Deep Learning Foundations

**Duration:** 60 minutes · **Format:** lecture + discussion · **Hands-on:** [Take-home — From scratch to pre-trained](../../projects/ml_foundations_takehome/README.md)

> **Big idea.** Every model in Lecture 01, from CLIP to SAM to a robot policy, is built from the same few
> ideas: choose a **model family**, a **loss** that says what "good" means, an **optimizer** that lowers it,
> and **data** that decides what is learned. This lecture walks the ladder from classical statistical
> learning to today's recipe of **pre-training on huge unlabeled data, then post-training** for a task or for
> human preferences. All the plots and images here come from small experiments you can rerun on a laptop.

---

## Agenda

| Time | Block | Key question |
|------|-------|--------------|
| 0–5 | 1. What is learning? | What are the four ingredients of every ML system? |
| 5–15 | 2. Statistical learning | Why does a model that fits training data fail on new data, and why do huge networks not? |
| 15–22 | 3. Discriminative vs generative | Model p(y \| x) or p(x)? |
| 22–30 | 4. Supervised, unsupervised, self-supervised, reinforcement | Where does the learning signal come from? |
| 30–42 | 5. Deep learning: MLP, backprop, CNN, Transformer | How do we build and train big function approximators? |
| 42–47 | 6. Representation learning | What makes a feature space good? |
| 47–57 | 7. Pre-training and post-training | How are foundation models actually made? |
| 57–60 | 8. Summary + take-home | |

---

## 1. What is learning? (5 min)

A learning system finds a function $f_\theta$ from examples. Every method in this course is a choice of
four ingredients:

| Ingredient | Question | Examples |
|---|---|---|
| **Data** $\mathcal{D}$ | What do we learn from? | labeled images, image–text pairs, unlabeled video, rewards |
| **Model** $f_\theta$ | Which functions can we represent? | linear model, decision tree, CNN, Transformer |
| **Loss** $\mathcal{L}$ | What does "good" mean? | cross-entropy, squared error, contrastive loss, reward |
| **Optimizer** | How do we find good $\theta$? | closed form, SGD, Adam, evolution, RL policy gradient |

```mermaid
flowchart LR
  D[Data] --> M["Model f_θ"]
  M --> P[Prediction]
  P --> L[Loss]
  Y[Target / reward] --> L
  L -- gradient --> O[Optimizer]
  O -- update θ --> M
```

**Empirical risk minimization (ERM):** we cannot minimize the error on all future data (the *risk*), so we
minimize the average loss on the training set and hope it transfers:

$$
\hat\theta = \arg\min_\theta \; \frac{1}{n}\sum_{i=1}^n \mathcal{L}\big(f_\theta(x_i), y_i\big) \;+\; \lambda\, \Omega(\theta)
$$

The regularizer $\Omega$ (for example weight decay $\|\theta\|^2$) encodes a preference for simpler solutions.
The rest of the lecture is about **when this hope is justified**.

---

## 2. Statistical learning (10 min)

**Key concepts**

| Concept | One-line definition |
|---|---|
| Generalization gap | test error − training error |
| Bias | error from a model family too simple to fit the truth (underfitting) |
| Variance | error from sensitivity to the particular training sample (overfitting) |
| Maximum likelihood (MLE) | choose $\theta$ that makes the data most probable; cross-entropy and squared error are MLE losses |
| MAP / regularization | add a prior $p(\theta)$; a Gaussian prior gives weight decay |
| Cross-validation | estimate test error by holding out parts of the training set |
| Train / val / test | tune on validation, report on a test set you **never** tune on |

For squared error the expected test error decomposes as

$$
\mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\mathrm{Var}\big[\hat f(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}
$$

![Under- and overfitting](figures/01_fit_regimes.png)

*15 noisy points from a sine curve. Degree 1 underfits (high bias), degree 12 passes through every
point and explodes between them (high variance). Training error keeps falling; test error forms a U.*

![Double descent](figures/02_double_descent.png)

*The classical U is not the whole story. With random-feature regression, test error peaks exactly when
the number of parameters equals the number of samples, then **falls again** as the model grows
(Belkin et al., 2019). Among the many solutions that fit the data exactly, gradient descent and the
min-norm solution pick a smooth one. This is one reason why networks with millions of parameters
trained on thousands of images can still generalize.*

**Talking points**

- Why the test set must stay untouched: every decision made by looking at it leaks information
  (the "benchmark overfitting" problem from Lecture 01).
- Practical regularizers in deep learning: weight decay, data augmentation, dropout, early stopping,
  and, most powerful of all, **more data** or **pre-training**.
- Ask the class: *where is a 7B-parameter VLM on the double-descent curve?*

---

## 3. Discriminative vs generative learning (7 min)

| | Discriminative | Generative |
|---|---|---|
| Learns | $p(y \mid x)$, or just a decision boundary | $p(x \mid y)\,p(y)$, or $p(x)$ |
| Classical examples | logistic regression, SVM, decision trees | Naive Bayes, Gaussian discriminant analysis, HMMs |
| Deep examples | ResNet / ViT classifiers, detectors, CLIP's contrastive loss | VAE, GAN, normalizing flows, diffusion, autoregressive LLMs |
| Can sample new $x$? | no | yes |
| Strength | usually the most accurate classifier | models the data itself: sampling, missing data, density, anomalies |

![Discriminative vs generative](figures/03_disc_vs_gen.png)

*Left: logistic regression only learns the boundary. Middle: a Gaussian model of each class gives a
curved boundary **and** a density you can sample from. Right: on real data (breast-cancer dataset, 30
splits per point), Naive Bayes reaches its plateau after about 40 examples, while logistic regression
keeps improving and is more accurate at every size here. The theory (Ng & Jordan, 2001) says the
generative model converges faster to a **worse** asymptote.*

**The modern twist.** The line has blurred. Large *generative* models (LLMs, diffusion) are now the best
source of features for *discriminative* tasks, and a VLM answers a classification question by
*generating* the class name. Generative pre-training plus discriminative use is the foundation-model recipe.

**Deep generative model families** (preview of Lecture 01 §5)

| Family | Trains by | Samples by |
|---|---|---|
| VAE | maximizing a lower bound on $\log p(x)$ (ELBO) | decoding $z \sim \mathcal{N}(0, I)$ |
| GAN | generator vs. discriminator game | one forward pass |
| Autoregressive | next-token prediction: $\prod_t p(x_t \mid x_{<t})$ | one token at a time |
| Diffusion / flow matching | predicting the noise (or velocity) added to data | iterative denoising |

![Generative models trained live](figures/examples/ex_generative.jpg)

*Both models were trained in this script in about a minute on a CPU. Top: a VAE with a 2-D latent space
reconstructs digits, samples new ones, and organizes digit identity smoothly in latent space. Bottom: a
small diffusion model turns Gaussian noise into the two-moons distribution, step by step.*

---

## 4. Where does the learning signal come from? (8 min)

| Paradigm | Signal | Objective | Vision example |
|---|---|---|---|
| **Supervised** | human labels $(x, y)$ | cross-entropy, regression | ImageNet classification, COCO detection |
| **Unsupervised** | structure in $x$ alone | reconstruction, likelihood, clustering | PCA, k-means, autoencoders, VAEs |
| **Self-supervised** | labels made from the data itself | predict masked parts; match two views | MAE, DINOv2, CLIP (captions as free labels) |
| **Semi-supervised** | few labels + many unlabeled | supervised loss + consistency / pseudo-labels | FixMatch, auto-labeling (Lecture 01 project) |
| **Reinforcement** | scalar reward from acting | maximize expected return $\mathbb{E}[\sum_t \gamma^t r_t]$ | robot grasping, RLHF for VLMs |

![Unsupervised learning](figures/04_unsupervised.png)

*k-means never sees a label, yet its 10 clusters recover most digit classes (adjusted Rand index 0.67)
and its centroids look like prototype digits. Confusions happen where classes overlap (1/7/8/9).*

**Reinforcement learning in one slide.** An agent observes state $s_t$, takes action $a_t \sim \pi_\theta(a \mid s_t)$,
receives reward $r_t$. There is no correct answer to copy, only feedback. Two core ideas:

- **Exploration vs exploitation:** you must sometimes try actions that look worse to discover better ones.
- **Policy gradient (REINFORCE):** $\nabla_\theta J = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a \mid s)\,(R - b)\big]$.
  Increase the log-probability of actions that did better than a baseline $b$. This same equation
  powers RLHF and GRPO for LLMs and VLMs (§7).

![Bandit exploration](figures/05_rl_bandit.png)

*The 10-armed bandit (Sutton & Barto, Ch. 2), 1,000 runs. A purely greedy agent locks in its first
lucky arm and picks the best arm only ~35% of the time. With 10% random exploration it finds the best arm ~80% of the time.*

---

## 5. Deep learning fundamentals (12 min)

### 5a. Networks, backpropagation, optimization

- **MLP:** $h_{l+1} = \sigma(W_l h_l + b_l)$. With a nonlinearity $\sigma$ (ReLU, GELU) and enough units it can
  approximate any continuous function (universal approximation). *Depth* makes this efficient.
- **Backpropagation** = the chain rule applied from the loss backward through the computation graph;
  costs about 2× a forward pass. Autograd (PyTorch) does it for you.
- **Training recipe:** mini-batch SGD/AdamW, learning-rate warm-up + cosine decay, weight decay,
  normalization layers (BatchNorm in CNNs, LayerNorm in Transformers), residual connections so gradients
  flow through 100+ layers.

![Optimizers](figures/06_optimizers.png)

*On an ill-conditioned valley (100× steeper in one direction), plain SGD must use a tiny step and crawls
along the valley. Momentum builds speed along the consistent direction, and Adam rescales each
coordinate by its gradient history. Each optimizer's step size was tuned for lowest final loss.*

### 5b. Convolutional neural networks

Three **inductive biases** suited to images:

1. **Locality:** each unit sees a small neighbourhood (a 3×3 or 7×7 kernel).
2. **Weight sharing:** the same filter slides over the whole image, giving translation equivariance and far fewer parameters.
3. **Hierarchy:** pooling / striding shrinks the grid while channels grow, so receptive fields expand with depth.

Milestones: LeNet (1998) → AlexNet (2012) → VGG (2014) → **ResNet** (2015, residual connections) → EfficientNet (2019) → ConvNeXt (2022).

![CNN filters and feature maps](figures/examples/ex_cnn.jpg)

*Top: classical hand-designed filters next to ResNet-50's 64 **learned** first-layer filters, which
rediscover edge, color-blob and frequency detectors. Bottom: activation strength after each of ResNet-50's
four stages; the grid shrinks 56 → 7 while the channels grow 256 → 2048.*

### 5c. Transformers

Self-attention lets every token look at every other token:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V, \qquad Q = XW_Q,\; K = XW_K,\; V = XW_V
$$

A Transformer block is `x + MultiHeadAttention(LayerNorm(x))` then `x + MLP(LayerNorm(x))`. The
**Vision Transformer** (ViT, 2020) cuts an image into 16×16 patches and treats them as tokens.

| | CNN | Vision Transformer |
|---|---|---|
| Built-in bias | locality, translation equivariance | almost none: global attention from layer 1 |
| Data needed | works well from ~1M labeled images | needs ~100M+ images or strong augmentation / pre-training |
| Cost | linear in pixels | quadratic in number of tokens |
| Strength | efficient, robust on small data | scales best; same architecture for text, images, audio, actions |

![ViT tokens and position embeddings](figures/examples/ex_vit.jpg)

*Left: a 224×224 image becomes 196 patch tokens. Right: ViT-B/16 was never told the patches form a 2-D grid,
yet its learned position embeddings are most similar to their own row and column: the 2-D layout was learned from data.*

**Talking points:** the CNN vs ViT trade-off is the bias–variance trade-off from §2 in another form.
Strong priors help with little data; flexible models win with lots of data.

---

## 6. Representation learning (5 min)

A **representation** is the vector a model computes for an input (for example a ViT's [CLS] token). A
good representation makes downstream tasks **simple**: similar things are close, classes are linearly
separable, and irrelevant factors (lighting, pose) are ignored.

How to evaluate one (used throughout Lectures 01 and 03):

| Protocol | What is trained | Measures |
|---|---|---|
| k-NN | nothing | is the neighbourhood structure semantic? |
| Linear probe | one linear layer on frozen features | is the information linearly available? |
| Fine-tuning | everything | how good a starting point is it? |
| Zero-shot | nothing (text prompts) | is it aligned with language? |

![Representations](figures/examples/ex_representation.jpg)

*t-SNE of the same 1,797 digits in three feature spaces. A supervised network pulls classes into tight,
separated clusters. An autoencoder trained without labels compresses 64 → 16 dimensions while keeping
most of the class structure. On easy 8×8 digits raw pixels are already good. On real photos they are not
(see the take-home: 32×32 pixels give ~30% on CIFAR-10).*

---

## 7. Pre-training and post-training (10 min)

Foundation models are made in two phases.

```mermaid
flowchart LR
  A["Pre-training<br/>web-scale data, self-supervised<br/>(next token, masked patches, contrastive)"] --> B["Base model<br/>general features, no instructions"]
  B --> C["Supervised fine-tuning (SFT)<br/>curated demonstrations"]
  C --> D["Preference tuning<br/>RLHF (reward model + PPO) or DPO"]
  D --> E["RL with verifiable rewards<br/>(math, code, grounding) e.g. GRPO"]
  E --> F[Deployed assistant / VLM]
  B --> G["Task adaptation<br/>linear probe · LoRA · full fine-tune"]
  G --> H[Specialist model: medical, driving, ...]
```

### 7a. Pre-training

- **Objectives:** next-token prediction (GPT, LLaVA's LLM), masked prediction (BERT, MAE), contrastive (CLIP, SigLIP), self-distillation (DINOv2/v3).
- **Scaling laws:** loss falls as a power law in parameters $N$ and data $D$: $L(N, D) = E + A/N^{\alpha} + B/D^{\beta}$ (Kaplan et al. 2020; Hoffmann et al. 2022).
  Training compute is roughly $C \approx 6ND$ FLOPs.

![Scaling laws](figures/07_scaling_laws.png)

*Left: the published Chinchilla fit. For each compute budget there is an optimal model size; a model too
big for its data is as wasteful as one too small. Right: Chinchilla (2022) showed GPT-3-era models were
under-trained (~20 tokens per parameter is compute-optimal). Since then models are deliberately
**over-trained** (Llama 3 8B: ~1,900 tokens per parameter) because small models are cheaper to serve.*

### 7b. Post-training

| Stage | Data | Loss | Purpose |
|---|---|---|---|
| **Supervised fine-tuning (SFT)** | (prompt, ideal response) pairs; for VLMs image–instruction–answer triples (LLaVA) | cross-entropy on the response | follow instructions, output format |
| **RLHF** | human rankings of responses → reward model $r_\phi$ | PPO: maximize $r_\phi$ − β·KL(π ‖ π_SFT) | helpful, harmless, preferred answers |
| **DPO** | the same preference pairs, no reward model | classification-style loss on log-prob ratios | simpler, more stable RLHF alternative |
| **RL with verifiable rewards** (RLVR, GRPO) | problems with checkable answers (math, code, box IoU) | policy gradient with group-relative baseline | reasoning, grounding accuracy |

The KL term keeps the model close to its starting point. Without it, the policy "hacks" the reward model.
That is the exploration / reward problem from §4 at scale.

### 7c. Adapting a pre-trained vision model to your task

| Method | Trainable params (ViT-B/16, 10 classes) | When to use |
|---|---:|---|
| Zero-shot (CLIP prompt) | 0 | no labels at all |
| Linear probe | 7.7 K (0.01%) | few labels, frozen features already good |
| LoRA, rank 8 on Q and V | 0.3 M (0.3%) | moderate data; many tasks share one backbone |
| Fine-tune last block | 7.1 M (8%) | moderate data, some domain shift |
| Full fine-tuning | 86 M (100%) | lots of labels or a large domain shift (e.g. X-ray) |

LoRA (Hu et al., 2021) freezes $W$ and learns a low-rank update $W + BA$ with $B \in \mathbb{R}^{d\times r}, A \in \mathbb{R}^{r\times d}$, $r \ll d$.

---

## 8. Summary + take-home (3 min)

1. Every ML system = data + model + loss + optimizer; generalization is the real goal.
2. Classical theory (bias–variance) explains small models; over-parameterized networks add double descent.
3. Discriminative models predict; generative models also explain and sample the data, and are now the main pre-training engine.
4. Learning signals range from labels to raw data to rewards; foundation models use all three.
5. CNNs bake in image priors; Transformers learn them from scale.
6. Pre-training buys representations; post-training (SFT, preferences, RL, LoRA) shapes them for a task.

### Take-home: From scratch to pre-trained (6 hours)

Six short experiments, one per section of this lecture, on a laptop. Full spec:
[projects/ml_foundations_takehome](../../projects/ml_foundations_takehome/README.md).

| Q | Section | Experiment |
|---|---|---|
| Q1 | §2 Statistical learning | Bias–variance and double descent; does ridge regularization remove the peak? |
| Q2 | §3 Discriminative vs generative | Naive Bayes vs logistic regression learning curves; sample digits from a Gaussian class model |
| Q3 | §5 Deep learning | MLP vs CNN vs tiny ViT from scratch on CIFAR-10; SGD vs AdamW |
| Q4 | §6 Representations | PCA vs autoencoder vs supervised features, with a proper held-out evaluation |
| Q5 | §7 Pre-/post-training | Label efficiency: scratch vs DINOv2 k-NN / linear probe / fine-tuning (worked example) |
| Q6 | §4 RL | ε-greedy vs UCB vs policy gradient on a bandit; connect REINFORCE to RLHF |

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

**Statistical learning**
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., Ch. 2 and 7
- Belkin, Hsu, Ma & Mandal, *Reconciling modern machine learning practice and the bias–variance trade-off*, PNAS 2019
- Zhang et al., *Understanding deep learning requires rethinking generalization*, ICLR 2017

**Discriminative vs generative**
- Ng & Jordan, *On Discriminative vs. Generative Classifiers*, NeurIPS 2001
- Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014 · Ho, Jain & Abbeel, *DDPM*, NeurIPS 2020

**Learning paradigms**
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., Ch. 2 (bandits) and Ch. 13 (policy gradient)
- Balestriero et al., *A Cookbook of Self-Supervised Learning*, 2023

**Deep learning**
- S. Prince, *Understanding Deep Learning* (2023), Ch. 7 (backprop), 10 (CNNs), 12 (Transformers)
- He et al., *Deep Residual Learning (ResNet)*, CVPR 2016 · Vaswani et al., *Attention Is All You Need*, NeurIPS 2017
- Dosovitskiy et al., *An Image is Worth 16x16 Words (ViT)*, ICLR 2021 · Kingma & Ba, *Adam*, ICLR 2015

**Pre-training and post-training**
- Kaplan et al., *Scaling Laws for Neural Language Models*, 2020 · Hoffmann et al., *Chinchilla*, NeurIPS 2022
- Ouyang et al., *InstructGPT (RLHF)*, NeurIPS 2022 · Rafailov et al., *Direct Preference Optimization*, NeurIPS 2023
- Shao et al., *DeepSeekMath (GRPO)*, 2024 · Hu et al., *LoRA*, ICLR 2022 · Liu et al., *LLaVA*, NeurIPS 2023

---

### About the figures

- [`make_figures.py`](make_figures.py) computes every plot from small experiments (synthetic data,
  scikit-learn's digits and breast-cancer datasets) and the published Chinchilla fit. About 10 s on a CPU.
- [`make_examples.py`](make_examples.py) produces the example images: ResNet-50 (torchvision, ImageNet weights),
  ViT-B/16 (`google/vit-base-patch16-224-in21k`), and a VAE, a diffusion model, an autoencoder and an MLP trained in the script. About 30 s.
- Dog photo: COCO val2017 / Flickr, [CC BY-SA 2.0](http://farm9.staticflickr.com/8325/8113006533_a2d7ac54d0_z.jpg).
- The LoRA / fine-tuning parameter counts in §7c are computed for ViT-B/16 with a 10-class head.
