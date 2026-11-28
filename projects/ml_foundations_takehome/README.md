# Take-home: From Scratch to Pre-trained

**Level:** senior undergraduate / early graduate · **Time limit:** 6 hours · **Team:** individual
**Compute:** a laptop (Apple Silicon / CPU) or a free Colab T4. Every experiment trains in minutes.

Accompanies [Lecture 02 — Machine Learning & Deep Learning Foundations](../../lectures/02_ml_foundations/README.md).

## The research question

Lecture 02 claimed a chain of ideas: regularization controls generalization, generative and discriminative
models trade data efficiency for accuracy, self-supervised pretext tasks only help when they match the
downstream task, CNNs carry useful priors that Transformers must learn from data, and pre-training on
unlabeled data replaces most of the labels you would otherwise need.
**Test each claim yourself.** Each question is one small, controlled experiment; report what you find,
including when it contradicts the lecture.

```bash
pip install torch torchvision transformers scikit-learn matplotlib
```

Starting points: [`../../lectures/02_ml_foundations/make_figures.py`](../../lectures/02_ml_foundations/make_figures.py)
already contains working code for the double-descent, discriminative-vs-generative, self-supervised
pretext-task and bandit experiments, and [`label_efficiency.py`](label_efficiency.py) is a complete worked example for Q5.

## Questions (time guide in brackets)

### Q1. Bias, variance and double descent (45 min) — Lecture §1–2
1. Reproduce the double-descent curve (`fig_double_descent`). Then replace the min-norm solution by ridge
   regression with λ ∈ {1e-4, 1e-2, 1}. Plot all curves on one axis. What happens to the peak?
2. Vary the number of training samples n ∈ {50, 100, 200} at fixed noise. Where does the peak move, and why?
3. In two sentences: why does this help explain why large networks generalize?

### Q2. Discriminative vs generative (45 min) — Lecture §3–4
1. On scikit-learn's digits, plot test error vs. training size (10 → 1,000) for Gaussian Naive Bayes,
   QDA (with `reg_param`), and logistic regression. Use ≥ 20 random splits per point and show error bars.
2. Fit one Gaussian per digit class (mean + regularized covariance) and **sample** 10 new digits per class.
   Show them. Can logistic regression do this? Why not?
3. Is there any training size at which the generative model wins? Relate your answer to Ng & Jordan (2001).

### Q3. Deep learning from scratch: architectures and optimizers (75 min) — Lecture §6
Use CIFAR-10 with 5,000 training images (500/class) and the standard test split (or 2,000 test images).
1. Train, with the same budget (e.g. 3,000 steps, batch 128, augmentation on), an **MLP**, the **small
   CNN** in `label_efficiency.py`, and a **tiny ViT** (patch 4, dim 128, depth 6, 4 heads; ~1.2M params).
   Report accuracy and parameter counts. Which architecture wins at this data size, and why (inductive bias)?
2. For the CNN, compare SGD (lr 0.1, momentum 0.9) vs. SGD without momentum vs. AdamW (lr 2e-3).
   Plot training-loss curves. Then remove BatchNorm: what changes?
3. Optional: double the training set to 10,000 images. Does the gap between CNN and ViT shrink?

### Q4. Self-supervised pretext tasks (45 min) — Lecture §5
Start from `fig_ssl_pretext` in `make_figures.py` (a small CNN pre-trained on unlabeled digits with five
pretext tasks, then linear-probed).
1. Rerun it with 3 seeds and report mean ± std. Are the differences in the lecture's figure larger than the noise?
2. **Augmentations define invariances.** For the SimCLR-style loss, remove each augmentation in turn (shift,
   noise, erasing). Which one matters most? Then sweep the temperature τ ∈ {0.05, 0.2, 1.0}.
3. The lecture claims rotation prediction hurts because a rotated 6 looks like a 9. Test it: restrict rotations
   to {0°, 180°} or {0°, 90°}, or remove 6 and 9 from the data. Does rotation pretraining recover?
4. Add one self-distillation variant (BYOL- or SimSiam-style: predictor head + stop-gradient, no negatives).
   Show what happens **without** the stop-gradient (hint: measure the std of the embeddings: collapse).

### Q5. Pre-training and post-training: label efficiency (60 min) — Lecture §7–8
1. Run `python label_efficiency.py --out results/` and reproduce the worked example below. Look at the
   code first: what exactly is frozen, what is trained, and on which images?
2. Add **one** post-training method between "linear probe" and "full fine-tuning": either fine-tune only
   the last Transformer block, or implement LoRA (rank 8 on the query and value projections; ~20 lines with
   a wrapper around `nn.Linear`). Report accuracy and trainable-parameter count at k = 10 and 100.
3. Replace DINOv2 with a CLIP image encoder (`openai/clip-vit-base-patch32`) for the linear probe.
   Which pre-training signal (self-supervised vs. image–text) transfers better to CIFAR-10?

### Q6. Learning from reward (30 min) — Lecture §8
1. On the 10-armed bandit (`fig_bandit`), add **UCB** (c = 2) and compare with ε-greedy (ε = 0.1).
2. Implement a **policy-gradient** agent: softmax policy over arms with preferences θ, update
   θ ← θ + α (r − b) ∇ log π(a). Compare with and without the baseline b (running mean reward).
3. In three sentences, map your policy-gradient agent onto RLHF / GRPO for a VLM: what are the
   "arms", the "reward" and the "baseline" there?

## Deliverables

A single notebook or PDF (≤ 8 pages of figures and text) with, for each question, the plot(s), a short
table, and 2–4 sentences of interpretation. Put code in a zip or repo link. Plots must have labeled axes,
error bars where you used multiple seeds, and stated test-set sizes.

## Grading

| Component | Weight |
|---|---|
| Correct, controlled experiments (fixed seeds, held-out test sets, fair budgets) | 35% |
| Quality of plots and tables | 20% |
| Interpretation: links results to the lecture's claims, including disagreements | 35% |
| Clarity and reproducibility | 10% |

## Worked example (Q5): results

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
