# Ensemble Methods

**Interactive visualization:** [06_ensembles_interactive.html](resources/06_ensembles_interactive.html)

---

## 1. Why Does Any Single Model Fail?

You have already learned logistic regression, k-NN, Naive Bayes, and decision trees. Each one has a distinct failure mode: logistic regression can't capture non-linear interactions without manual feature engineering; k-NN degrades in high dimensions; Naive Bayes breaks the moment features correlate; a single decision tree, if grown deep, memorizes the training data and performs badly on anything slightly different (overfitting), while if kept shallow, it misses complex patterns (underfitting).

These failure modes are not bugs in the algorithms — they are fundamental. Every model you will ever train is a guess about what the true pattern in the data looks like, learned from a finite, noisy sample. The guess will be wrong in some direction, either because the model family is too rigid to represent reality (bias) or because the estimate is too sensitive to the particular training examples you happened to see (variance).

**Ensemble methods** are the idea that you can combine many imperfect models and get something better than any single one. This is not alchemy — there is a precise mathematical reason it works, rooted in the bias-variance decomposition. Importantly, ensembles are not tied to any particular model class — you can ensemble linear models, k-NN, trees, or anything else — though in practice decision trees dominate because they are fast to train and their weaknesses are exactly the kind that ensembling fixes well.

---

## 2. The Bias-Variance Decomposition

Suppose the true relationship is $y = f(x) + \varepsilon$, where $\varepsilon$ is irreducible noise with mean 0 and variance $\sigma^2$. You train a model $\hat{f}(x)$ and measure how far off it is using squared error. It turns out the expected error at a single test point $x$ decomposes exactly as:

$$\mathbb{E}\left[(y - \hat{f}(x))^2\right] = \underbrace{\left(\mathbb{E}[\hat{f}(x)] - f(x)\right)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\left[\left(\hat{f}(x) - \mathbb{E}[\hat{f}(x)]\right)^2\right]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Noise}}$$

*In words:* the total error is the sum of three parts.

- **Bias²** is how far the average prediction (averaged over all datasets you could have trained on) is from the truth. A linear model fitting a curved pattern has high bias — it is systematically wrong.
- **Variance** is how much the prediction changes when you train on a different random sample of the same size. A very deep decision tree has high variance — tiny changes in training data produce wildly different trees.
- **Noise** ($\sigma^2$) is the irreducible randomness in the labels themselves. No model can do better than this floor.

The cruel trade-off: reducing bias usually increases variance, and vice versa. A shallow decision tree (low variance, high bias) is too rigid. A deep tree (low bias, high variance) is too jittery.

**This is exactly the gap ensemble methods are designed to fill.** Each family of ensemble methods attacks a different part of this equation.

- **Bagging** reduces variance without changing bias — by averaging many high-variance models.
- **Boosting** reduces bias without directly targeting variance — by sequentially correcting the systematic errors of a family of simple models.
- **Stacking** learns which combination of diverse models is best for your specific problem.

---

## 3. Three Families at a Glance

Before going deep into any one method, here is the landscape:

| Family | Trains models | Goal | Canonical algorithm |
|--------|--------------|------|---------------------|
| Bagging | In parallel, independently | Reduce variance | Random Forest |
| Boosting | Sequentially, each corrects the last | Reduce bias | AdaBoost, Gradient Boosting |
| Stacking | Independently, then a meta-model combines | Reduce both | Stacked Generalization |

---

## 4. Bagging (Bootstrap Aggregating)

### 4.1 The Intuition

Think about how a doctor gets a second opinion, or how a court asks twelve jurors instead of one. Averaging independent judgements reduces the chance that any single quirky viewpoint dominates. If twelve jurors each independently assess evidence, even if one juror is unusually biased by a personal anecdote, their eleven colleagues cancel it out.

The same logic applies to models. Suppose you have $M$ models trained on independent datasets, each with prediction variance $\sigma^2$ and zero correlation with each other. The variance of their average is $\sigma^2 / M$ — it shrinks linearly with the number of models. This is the core of bagging.

The problem in practice is you only have one training dataset. You can't collect $M$ independent ones. Bootstrap sampling is the workaround.

### 4.2 Bootstrap Sampling

A **bootstrap sample** is a dataset of the same size $n$ created by sampling your training set **with replacement**. Some points appear twice; some appear three times; some don't appear at all.

What fraction of the original data ends up in a typical bootstrap sample? The probability that a specific point is *excluded* from a single draw is $(1 - 1/n)$. Over $n$ draws it is $(1 - 1/n)^n$, which converges to $e^{-1} \approx 0.368$ as $n \to \infty$. So each bootstrap sample contains about **63.2%** of the unique original points, and roughly 36.8% are left out — those are called **out-of-bag** (OOB) examples. They become a free validation set, which we'll use later.

### 4.3 The Bagging Algorithm

```
Bagging(dataset D, model_class M, T trees):
    for t = 1 to T:
        Bₜ = bootstrap_sample(D)         # sample n points with replacement
        hₜ = train(M, Bₜ)                # train a model on this sample
    return ensemble {h₁, …, hT}

Predict(x):
    for classification: majority vote over {h₁(x), …, hT(x)}
    for regression:     average of {h₁(x), …, hT(x)}
```

Any base model class (e.g., linear models, k-NN, etc.) $M$ can go in there, though decision trees are by far the most common choice in practice.

### 4.4 A Worked Example

**Dataset** (6 points, binary classification):

| x | y |
|---|---|
| 1 | + |
| 2 | + |
| 3 | − |
| 4 | + |
| 5 | − |
| 6 | − |

We create three bootstrap samples (each of size 6, sampling with replacement) and train a decision stump (depth-1 tree) on each:

**Bootstrap sample B₁:** draw indices {1, 1, 2, 4, 4, 6} → labels {+, +, +, +, +, −}
The stump sees 5 positives and 1 negative. Best split: $x \leq 5.5$ → predict **+**, else predict −.

**Bootstrap sample B₂:** draw indices {3, 3, 5, 5, 5, 6} → labels {−, −, −, −, −, −}
All negatives in this sample! The stump predicts **−** for everything.

**Bootstrap sample B₃:** draw indices {1, 2, 2, 4, 4, 4} → labels {+, +, +, +, +, +}
All positives. The stump predicts **+** for everything.

**Query: what is the class of a new point $x = 3.5$?**
- $h_1(3.5) =$ **+** (x ≤ 5.5)
- $h_2(3.5) =$ **−**
- $h_3(3.5) =$ **+**

Majority vote: 2 votes for +, 1 for − → **final prediction: +**

Notice that $h_2$ was trained on an unusual bootstrap sample (all negatives) and would misclassify everything. But the ensemble overrides it. This is the key: even if some base models are poor due to unlucky sampling, the majority can't all be poor in the same direction at the same time.

### 4.5 Why Bagging Reduces Variance: The Math

If $M$ base models each have variance $\sigma^2$ and pairwise correlation $\rho$, the variance of their average is:

$$\text{Var}\left(\frac{1}{M}\sum_{t=1}^{M} h_t(x)\right) = \rho \sigma^2 + \frac{1-\rho}{M} \sigma^2$$

As $M \to \infty$, the second term vanishes but the first doesn't. The floor of the variance is $\rho \sigma^2$ — **the correlation between models is the bottleneck**. Even with infinite trees, if they're highly correlated, you get little benefit.

Correlation between bagged trees is unavoidable because they're all trained on the same features and largely overlapping datasets. This is the problem **Random Forests** solve.

### 4.6 Random Forests

Random Forest is bagging applied to decision trees with one key modification: at each split during tree construction, only a random subset of $m$ features is considered as candidates. For classification, the default is $m = \sqrt{p}$ (where $p$ is the total number of features); for regression, $m = p/3$.

Why does this help? The most informative feature tends to dominate the root split across all trees. When that strong feature is occasionally excluded from consideration, other features get a chance to be the root splitter — the trees diverge in their structure, and $\rho$ drops. Empirically, Random Forest reduces $\rho$ enough that adding more trees keeps improving accuracy well past 100 trees (though the gains diminish after a few hundred).

The full Random Forest algorithm:

```
RandomForest(dataset D, T trees, m features per split):
    for t = 1 to T:
        Bₜ = bootstrap_sample(D)
        hₜ = grow_tree(Bₜ, max_features=m)   # at each node, sample m features
    return ensemble {h₁, …, hT}
```

**Out-of-Bag Error.** Recall that each tree $h_t$ was trained on a bootstrap sample, and roughly 36.8% of examples were excluded from $B_t$. For each training example $i$, you can collect the predictions of all trees for which example $i$ was out-of-bag, and take a majority vote. This gives you a validation-set-like estimate of generalization error — called the **OOB error** — without ever holding out a separate validation set.

**Feature Importance.** After training, you can ask: how much did each feature contribute? One standard method is **Mean Decrease in Impurity (MDI)**: for each feature, sum the weighted impurity reduction across all nodes in all trees where that feature was used to split. Features that are useful across many trees get high importance scores. This makes Random Forest naturally interpretable at the feature level even though individual tree structures are complex.

---

## 5. Boosting

### 5.1 Why Boosting Is a Different Animal

Bagging's job is variance reduction: make many diverse models and average. Boosting's job is fundamentally different — it reduces **bias** by building a sequence of models where each one focuses on the **mistakes** of the previous ones.

The key metaphor: instead of asking many independent experts, you ask an expert, identify the cases they got wrong, and ask the next expert to focus specifically on those hard cases. Then you compose all the experts' opinions into a final verdict.

This sequential nature means boosting models are *not* independent. Each model depends on what the previous ones got wrong. This is the source of both its power and its risks.

### 5.2 AdaBoost (Adaptive Boosting)

AdaBoost was introduced in 1995 by Freund and Schapire. The key idea: two kinds of weights work together. **Example weights** $w_i$ control which training points the next learner focuses on — initially all equal, but misclassified examples get upweighted after each round so the next learner is forced to fix what previous ones got wrong. **Model weights** $\alpha_t$ control how much each trained learner contributes to the final vote — better learners earn higher $\alpha_t$. The final classifier combines both: $H(x) = \text{sign}(\sum_t \alpha_t \cdot h_t(x))$.

#### The Algorithm

Assume binary classification with labels $y_i \in \{-1, +1\}$.

```
AdaBoost(dataset {(x₁,y₁),…,(xₙ,yₙ)}, T rounds):
    Initialize: wᵢ = 1/n  for all i

    for t = 1 to T:
        1. Train weak learner hₜ on data weighted by {wᵢ}
        2. Compute weighted error:  εₜ = Σᵢ wᵢ · 𝟏[hₜ(xᵢ) ≠ yᵢ]
        3. Compute classifier weight:  αₜ = ½ ln((1 − εₜ) / εₜ)
        4. Update example weights:
               wᵢ ← wᵢ · exp(−αₜ · yᵢ · hₜ(xᵢ))
        5. Normalize: wᵢ ← wᵢ / Σⱼ wⱼ

    Return: H(x) = sign(Σₜ αₜ · hₜ(x))
```

Three things to understand in detail:

**Why $\alpha_t = \frac{1}{2} \ln\frac{1-\varepsilon_t}{\varepsilon_t}$?**
When $\varepsilon_t = 0.5$ (the weak learner is just guessing randomly), $\alpha_t = 0$ — that classifier contributes nothing to the final vote. When $\varepsilon_t \to 0$ (near-perfect), $\alpha_t \to +\infty$ — it dominates the vote. When $\varepsilon_t > 0.5$ (worse than chance), $\alpha_t < 0$ — the classifier's prediction is flipped. This formula is derived from minimizing an exponential loss; it is not arbitrary.

**Why the weight update $\exp(-\alpha_t \cdot y_i \cdot h_t(x_i))$?**
When example $i$ is correctly classified, $y_i \cdot h_t(x_i) = +1$, so the weight gets multiplied by $e^{-\alpha_t} < 1$ — it shrinks. When misclassified, $y_i \cdot h_t(x_i) = -1$, weight gets multiplied by $e^{+\alpha_t} > 1$ — it grows. After normalization, the misclassified examples collectively hold more weight in the next round's training.

> **Side note — multi-class AdaBoost:** The binary assumption ($y \in \{-1, +1\}$) is baked into the $\alpha_t$ formula, where "better than random" means $\varepsilon_t < 0.5$. For $K$ classes, random chance is $1/K$, so the formula becomes $\alpha_t = \frac{1}{2}\ln\frac{1-\varepsilon_t}{\varepsilon_t} + \ln(K-1)$. This ensures a random classifier still gets $\alpha_t = 0$. This extension is called **SAMME** and is what scikit-learn uses.

**Why "weak learner"?** AdaBoost only requires that each $h_t$ does better than random — $\varepsilon_t < 0.5$. It can be a decision stump. The proof shows that if every weak learner exceeds 50% accuracy, the training error of the ensemble goes to zero exponentially fast with $T$.

#### Worked Example: 3 Rounds on 10 Points

**Dataset:**

| x  | y  |
|----|----|
| 1  | +1 |
| 2  | +1 |
| 3  | +1 |
| 4  | −1 |
| 5  | −1 |
| 6  | −1 |
| 7  | +1 |
| 8  | +1 |
| 9  | +1 |
| 10 | −1 |

Pattern: three positives, three negatives, three positives, one negative. No single threshold can correctly separate all ten — any stump will make at least 3 errors.

**Initial weights:** $w_i = 0.1$ for all $i$.

---

**Round 1**

Try all possible thresholds. The best stump: **$h_1$: predict $+1$ if $x \leq 3.5$, else $-1$**.

| Points correctly classified | Points misclassified |
|----------------------------|---------------------|
| 1, 2, 3 (y=+1, pred=+1) | 7, 8, 9 (y=+1, pred=−1) |
| 4, 5, 6, 10 (y=−1, pred=−1) | |

Weighted error:
$$\varepsilon_1 = 3 \times 0.1 = 0.300$$

Classifier weight:
$$\alpha_1 = \frac{1}{2}\ln\frac{1-0.3}{0.3} = \frac{1}{2}\ln\frac{7}{3} = \frac{1}{2}\times 0.847 = \mathbf{0.424}$$

Weight update (before normalization):
- Correct examples (1–6, 10): $0.1 \times e^{-0.424} = 0.1 \times 0.655 = 0.0655$
- Wrong examples (7, 8, 9): $0.1 \times e^{+0.424} = 0.1 \times 1.528 = 0.1528$

Normalization factor: $Z_1 = 7 \times 0.0655 + 3 \times 0.1528 = 0.4585 + 0.4584 = 0.917$

**Normalized weights after Round 1:**

| Group | Points | Weight each |
|-------|--------|------------|
| Correct | 1, 2, 3, 4, 5, 6, 10 | $0.0655 / 0.917 = \mathbf{0.0714}$ |
| Misclassified | 7, 8, 9 | $0.1528 / 0.917 = \mathbf{0.1667}$ |

The three hard examples (7, 8, 9) now have more than twice the weight of any other point.

---

**Round 2**

With points 7, 8, 9 weighted heavily, the next stump should focus on getting them right. The best stump: **$h_2$: predict $+1$ if $x \geq 6.5$, else $-1$**.

- Points 7, 8, 9: $x \geq 6.5$, pred $=+1$, $y=+1$ → **correct** (weight 0.1667 each)
- Points 4, 5, 6: $x < 6.5$, pred $=-1$, $y=-1$ → **correct** (weight 0.0714 each)
- Points 1, 2, 3: $x < 6.5$, pred $=-1$, $y=+1$ → **wrong** (weight 0.0714 each)
- Point 10: $x \geq 6.5$, pred $=+1$, $y=-1$ → **wrong** (weight 0.0714)

Weighted error:
$$\varepsilon_2 = 3 \times 0.0714 + 1 \times 0.0714 = 4 \times 0.0714 = \mathbf{0.2856}$$

Classifier weight:
$$\alpha_2 = \frac{1}{2}\ln\frac{1-0.2856}{0.2856} = \frac{1}{2}\ln(2.502) = \frac{1}{2}\times 0.917 = \mathbf{0.459}$$

Weight update:
- Wrong (1, 2, 3, 10): $w \times e^{+0.459} = 0.0714 \times 1.583 = 0.1130$
- Correct (4, 5, 6): $0.0714 \times e^{-0.459} = 0.0714 \times 0.632 = 0.0451$
- Correct (7, 8, 9): $0.1667 \times e^{-0.459} = 0.1667 \times 0.632 = 0.1054$

$Z_2 = 4 \times 0.1130 + 3 \times 0.0451 + 3 \times 0.1054 = 0.452 + 0.135 + 0.316 = 0.903$

**Normalized weights after Round 2:**

| Group | Points | Weight each |
|-------|--------|------------|
| Wrong in R2 | 1, 2, 3, 10 | $0.1130/0.903 = \mathbf{0.1251}$ |
| Correct in R2 | 4, 5, 6 | $0.0451/0.903 = \mathbf{0.0499}$ |
| Correct in R2 | 7, 8, 9 | $0.1054/0.903 = \mathbf{0.1167}$ |

Now points 1, 2, 3, and 10 dominate (they were wrong in Round 2). Points 4, 5, 6 became very light.

---

**Round 3**

The heavy points now are 1, 2, 3 (y=+1) and 10 (y=−1). We need a stump that corrects them both. The best stump turns out to be: **$h_3$: predict $+1$ if $x \leq 9.5$, else $-1$**.

This predicts $+1$ for everything except point 10 (x=10 > 9.5).

- Points 1, 2, 3, 7, 8, 9: pred $=+1$, $y=+1$ → **correct**
- Point 10: pred $=-1$, $y=-1$ → **correct**
- Points 4, 5, 6: pred $=+1$, $y=-1$ → **wrong** (but they are currently light)

Weighted error:
$$\varepsilon_3 = 3 \times 0.0499 = \mathbf{0.1497}$$

Classifier weight:
$$\alpha_3 = \frac{1}{2}\ln\frac{1-0.1497}{0.1497} = \frac{1}{2}\ln(5.68) = \frac{1}{2}\times 1.737 = \mathbf{0.869}$$

---

**Final Classifier**

$$H(x) = \text{sign}\!\left(0.424 \cdot h_1(x) + 0.459 \cdot h_2(x) + 0.869 \cdot h_3(x)\right)$$

Verify every point:

| x | $h_1$ | $h_2$ | $h_3$ | Weighted sum | $H(x)$ | $y$ | ✓ |
|---|-------|-------|-------|--------------|---------|-----|---|
| 1 | +1 | −1 | +1 | 0.424−0.459+0.869 = **+0.834** | +1 | +1 | ✓ |
| 2 | +1 | −1 | +1 | +0.834 | +1 | +1 | ✓ |
| 3 | +1 | −1 | +1 | +0.834 | +1 | +1 | ✓ |
| 4 | −1 | −1 | +1 | −0.424−0.459+0.869 = **−0.014** | −1 | −1 | ✓ |
| 5 | −1 | −1 | +1 | −0.014 | −1 | −1 | ✓ |
| 6 | −1 | −1 | +1 | −0.014 | −1 | −1 | ✓ |
| 7 | −1 | +1 | +1 | −0.424+0.459+0.869 = **+0.904** | +1 | +1 | ✓ |
| 8 | −1 | +1 | +1 | +0.904 | +1 | +1 | ✓ |
| 9 | −1 | +1 | +1 | +0.904 | +1 | +1 | ✓ |
| 10 | −1 | +1 | −1 | −0.424+0.459−0.869 = **−0.834** | −1 | −1 | ✓ |

**All 10 points correctly classified in 3 rounds** — each using only a single decision stump. No single stump could solve this pattern (any stump misclassifies at least 3 points), but their weighted combination does.

Notice how $h_3$ has the largest $\alpha$ (0.869) — it achieved the lowest weighted error (0.1497) because it was trained when the weights were already well-calibrated. The ensemble naturally amplifies the most reliable weak learner.

### 5.3 Gradient Boosting

The core idea is simpler than the name suggests. Imagine you've made a prediction for every training point. You have errors — some points you predicted too high, some too low. Instead of reweighting examples like AdaBoost, Gradient Boosting takes a more direct approach: **train the next model specifically on those errors, then add it to the ensemble**.

For regression with squared error, $F(x_i)$ denotes the current ensemble's prediction for point $x_i$ — the running sum of all trees added so far. The loss for one point is $L_i = \frac{1}{2}(y_i - F(x_i))^2$ — half the squared gap between the truth and what the ensemble currently predicts. The "error" we care about is the residual $r_i = y_i - F(x_i)$ — how far off the current ensemble is for each point. Now here is the key move: instead of predicting $y$ directly with the next tree, you **train the next tree to predict the residuals**. Why? Because if the current ensemble predicts 4 but the true value is 7, the residual is +3. If the next tree then predicts +3 for that point, you **add that number to the current prediction**: $4 + 3 = 7$ — exactly right. This is different from bagging where models vote. Here the ensemble is a running sum: $F_m(x) = F_{m-1}(x) + h_m(x)$. Each tree contributes a correction on top of whatever the previous ensemble already predicted.

So the recipe is: (1) start with a constant prediction — the mean of $y$, which is the best single-number guess; (2) compute residuals — what the ensemble still gets wrong; (3) fit a small tree to those residuals; (4) add that tree's output (the correction) to the current running prediction; (5) recompute residuals and repeat. Each round the ensemble inches closer to the truth.

The word "gradient" comes from the generalization. For squared error, take the derivative of the loss with respect to the current prediction $F(x_i)$: $\frac{\partial L_i}{-\partial F(x_i)} = \frac{1}{2} \cdot 2\,(y_i - F(x_i)) \cdot (-1) = -(y_i - F(x_i))$. Negate it and you get exactly $r_i = y_i - F(x_i)$ — the residual. So "fitting to residuals" is literally one step of gradient descent on the loss. But this only works out so cleanly for squared error. Swap in a different loss function (log-loss for classification, quantile loss for prediction intervals) and the residual formula changes — but the gradient of that loss still tells you the right direction to fit toward. "Gradient boosting" is just the unified name for this pattern across any differentiable loss.

#### The Algorithm

```
GradientBoosting(dataset D, loss L, T rounds, learning_rate η):
    Initialize: F₀(x) = argmin_γ Σᵢ L(yᵢ, γ)      # constant prediction
                                                      # for MSE: mean(y)

    for m = 1 to T:
        1. Compute pseudo-residuals:
               rᵢ = −∂L(yᵢ, F_{m-1}(xᵢ)) / ∂F_{m-1}(xᵢ)
               # for MSE: rᵢ = yᵢ − F_{m-1}(xᵢ)

        2. Fit a regression tree hₘ to {(xᵢ, rᵢ)}

        3. Update ensemble:
               Fₘ(x) = F_{m-1}(x) + η · hₘ(x)

    Return: F_T(x)
```

The **learning rate** $\eta \in (0, 1]$ shrinks each tree's contribution. Smaller $\eta$ means slower learning but better generalization — you need more trees but each one overcommits less. The interplay between $\eta$ and the number of trees $T$ is the primary hyperparameter trade-off in gradient boosting.

#### Worked Example: 2 Rounds on 4 Points

**Dataset:**

| x | y |
|---|---|
| 1 | 3 |
| 2 | 1 |
| 3 | 5 |
| 4 | 7 |

**Initialization:**
$$F_0 = \text{mean}(y) = \frac{3+1+5+7}{4} = 4$$

**Round 1 — fit a depth-2 tree to residuals:**

Residuals $r = y - F_0$:

| x | y | $F_0$ | $r$ |
|---|---|-------|-----|
| 1 | 3 | 4 | **−1** |
| 2 | 1 | 4 | **−3** |
| 3 | 5 | 4 | **+1** |
| 4 | 7 | 4 | **+3** |

A depth-2 tree on these residuals finds:
- **Root split:** $x \leq 2.5$ — the left group (x=1,2) has residuals −1,−3; the right group (x=3,4) has residuals +1,+3. Splitting here maximally separates the sign of the residuals.
- **Left child split:** $x \leq 1.5$ — isolates x=1 (residual −1) from x=2 (residual −3). Leaf values: $-1$ and $-3$ respectively.
- **Right child split:** $x \leq 3.5$ — isolates x=3 (residual +1) from x=4 (residual +3). Leaf values: $+1$ and $+3$ respectively.

```
h₁:
x ≤ 2.5?
├── Yes → x ≤ 1.5?
│         ├── Yes (x=1): predict −1
│         └── No  (x=2): predict −3
└── No  → x ≤ 3.5?
          ├── Yes (x=3): predict +1
          └── No  (x=4): predict +3
```

With learning rate $\eta = 0.5$:

$$F_1(x) = F_0 + 0.5 \times h_1(x)$$

| x | $F_0$ | $h_1(x)$ | $0.5 \times h_1$ | $F_1$ | $y$ |
|---|-------|----------|-----------------|-------|-----|
| 1 | 4 | −1 | −0.5 | **3.5** | 3 |
| 2 | 4 | −3 | −1.5 | **2.5** | 1 |
| 3 | 4 | +1 | +0.5 | **4.5** | 5 |
| 4 | 4 | +3 | +1.5 | **5.5** | 7 |

Each prediction moved halfway toward its target. **MSE dropped from 5.00 → 1.25.**

**Round 2 — fit a tree to new residuals:**

Residuals $r = y - F_1$:

| x | $y$ | $F_1$ | $r$ |
|---|-----|-------|-----|
| 1 | 3 | 3.5 | **−0.5** |
| 2 | 1 | 2.5 | **−1.5** |
| 3 | 5 | 4.5 | **+0.5** |
| 4 | 7 | 5.5 | **+1.5** |

Observe: these are exactly **half** the Round 1 residuals. The same tree structure is optimal again, but with leaf values halved:

```
h₂:
x ≤ 2.5?
├── Yes → x ≤ 1.5?
│         ├── Yes (x=1): predict −0.5
│         └── No  (x=2): predict −1.5
└── No  → x ≤ 3.5?
          ├── Yes (x=3): predict +0.5
          └── No  (x=4): predict +1.5
```

With $\eta = 0.5$:

| x | $F_1$ | $h_2(x)$ | $0.5 \times h_2$ | $F_2$ | $y$ |
|---|-------|----------|-----------------|-------|-----|
| 1 | 3.5 | −0.5 | −0.25 | **3.25** | 3 |
| 2 | 2.5 | −1.5 | −0.75 | **1.75** | 1 |
| 3 | 4.5 | +0.5 | +0.25 | **4.75** | 5 |
| 4 | 5.5 | +1.5 | +0.75 | **6.25** | 7 |

**MSE dropped from 1.25 → 0.3125.**

**MSE at each stage:**

| Stage | MSE |
|-------|-----|
| $F_0 = 4$ | $(1+9+1+9)/4 = \mathbf{5.00}$ |
| $F_1$ | $(0.5^2+1.5^2+0.5^2+1.5^2)/4 = \mathbf{1.25}$ |
| $F_2$ | $(0.25^2+0.75^2+0.25^2+0.75^2)/4 = \mathbf{0.3125}$ |

Each round reduces MSE by a factor of 4 — because with learning rate 0.5 and a perfect-fit tree, the residuals halve each round, so the MSE (squared) drops by a factor of $0.5^2 \times 4 = 4$. This geometric convergence illustrates why gradient boosting with a small enough learning rate and enough trees can achieve very low training error.

**How prediction works — and what the final model looks like.** You never discard earlier trees. The final model is a chain of corrections: $F_2(x) = F_0 + 0.5 \cdot h_1(x) + 0.5 \cdot h_2(x)$. To predict for $x=4$, you run it through every tree and sum: $4 + 0.5 \times (+3) + 0.5 \times (+1.5) = 4 + 1.5 + 0.75 = 6.25$. There is no single final tree — the "model" is the initial constant plus all $T$ trees stacked in a chain, each one patching the residual left by everything before it.

```
F₂(x) = 4  +  0.5 × h₁(x)  +  0.5 × h₂(x)

           h₁                            h₂
         x ≤ 2.5?                      x ≤ 2.5?
        /         \                   /         \
   x ≤ 1.5?    x ≤ 3.5?         x ≤ 1.5?    x ≤ 3.5?
    /     \     /     \           /     \     /     \
  −1     −3   +1     +3        −0.5   −1.5  +0.5   +1.5
```

Each individual tree is interpretable on its own, but the ensemble as a whole is not a single tree — to predict any point you must run it through all $T$ trees and sum their outputs. This is the interpretability cost of gradient boosting: you gain accuracy by chaining many corrective trees, but lose the ability to read the model as a single decision path.

#### Gradient Boosting Hyperparameters

- **`n_estimators` (T)**: number of trees. More trees always reduces training error but risks overfitting. Tune jointly with `learning_rate`.
- **`learning_rate` (η)**: shrinks each tree's contribution. Lower η needs higher T. A common heuristic: η ≤ 0.1.
- **`max_depth`**: depth of each tree. Depth 1 (stumps) is the Adaboost-like regime. Depth 3–6 is typical for gradient boosting.
- **`subsample`**: fraction of training data sampled (without replacement) for each tree. Values < 1 add stochasticity and reduce overfitting — this variant is called **Stochastic Gradient Boosting**.
- **`min_samples_leaf`**: minimum examples in a leaf. Prevents very fine splits that fit noise.

### 5.4 XGBoost: The Engineering Masterpiece

XGBoost (2016, Tianqi Chen) is gradient boosting with four major engineering and algorithmic improvements:

1. **Regularized objective.** XGBoost adds explicit $L_1$ and $L_2$ penalties on the leaf weights to the loss: $\text{Obj} = L + \Omega(f)$ where $\Omega(f) = \gamma T + \frac{1}{2}\lambda \|w\|^2$ ($T$ = number of leaves, $w$ = leaf weights). This prevents individual trees from growing too complex.

2. **Second-order Taylor approximation.** Standard gradient boosting uses only the first derivative (gradient). XGBoost incorporates the second derivative (Hessian), giving a more precise direction for each update step and enabling closed-form optimal leaf weights.

3. **Histogram-based approximate splits.** Instead of trying every possible split point, XGBoost bins continuous features into histograms and searches bins. This reduces split-finding from $O(n)$ per feature per node to $O(B)$ where $B$ (number of bins, typically 256) is much smaller.

4. **Column and row subsampling.** Like Random Forest, XGBoost optionally samples features and/or training rows per tree, reducing overfitting and increasing speed.

The result: XGBoost and its successors (LightGBM, CatBoost) dominate Kaggle competitions on tabular data. A 2018 survey found that XGBoost appeared in more than half of winning solutions.

---

## 6. Stacking (Stacked Generalization)

### 6.1 The Core Idea

Bagging uses the same model class on different data. Boosting corrects one type of model sequentially. **Stacking** takes a different approach: train multiple *different* model types (called **level-0 learners** or **base models**), then train a second model (called the **meta-learner** or **level-1 model**) that learns how to best combine their outputs.

The meta-learner answers: given that model A predicts 0.7 and model B predicts 0.3 for this example, what should the final prediction be? It learns which base models to trust in which regions of the feature space.

### 6.2 The Cross-Validation Trick

There is a subtle problem with a naive stacking implementation: if you train the base models on the full training set and feed their predictions to the meta-learner, the base models have already seen every training example. Their predictions on training data are *in-sample* predictions — overly optimistic, not representative of what they'll predict on new data. The meta-learner would learn from misleadingly good-looking predictions and fail on the test set.

The fix is **out-of-fold (OOF) predictions**:

```
Stacking with k-fold cross-validation:
    Split training data into k folds: F₁, F₂, …, Fₖ

    for each base model M:
        for i = 1 to k:
            Train M on all folds except Fᵢ
            Predict on Fᵢ  → these are OOF predictions for fold i
        Stack all k OOF predictions into one column (length n)
    
    Build meta-feature matrix: columns = one per base model, rows = OOF predictions
    Train meta-learner on meta-feature matrix and true labels
    
    Final model:
        Retrain each base model on full training data
        For a new test point: each base model predicts → meta-learner combines
```

The OOF predictions act like a validation set for the meta-learner: each prediction was made by a model that hadn't seen that training point. This prevents the meta-learner from seeing inflated confidence from overfitted base models.

After the OOF loop you have $k$ partial models per base learner, each trained on a different 80% of the data. None has seen everything, so none can serve as the final model. You discard all of them and train one fresh model per base learner on 100% of the data — from scratch, same architecture — and that is what gets used at inference time. The cost adds up: for $m$ base models and $k$ folds, that is $m \cdot (k + 1)$ base model training runs plus one meta-learner train. With 2 base models and $k=5$: $2 \cdot 6 + 1 = 13$ training runs total.

### 6.3 When Does Stacking Help?

Stacking works best when the base models are **diverse** in the sense that they make uncorrelated errors. A random forest and a linear model disagree on different types of examples; a meta-learner can learn to defer to each in the right situations. Stacking two random forests with different random seeds is unlikely to help much — their errors are correlated.

Practical stacking often uses 3–5 diverse base models (e.g., Random Forest + Gradient Boosting + Ridge Regression + k-NN) and a simple meta-learner (ridge regression or logistic regression). Deep stacks (multiple levels) rarely help and are hard to tune.

---

## 7. Bagging vs. Boosting: The Comparison

| Aspect | Bagging (Random Forest) | Boosting (Gradient Boosting) |
|--------|------------------------|------------------------------|
| Training order | Parallel, independent | Sequential, dependent |
| Primary benefit | Variance reduction | Bias reduction |
| Typical tree depth | Deep (low bias) | Shallow (depth 3–6) |
| Overfitting risk | Low — adding more trees helps then plateaus | High — more rounds can overfit |
| Noisy labels | Robust (errors average out) | Sensitive (noisy labels get high weights) |
| Training speed | Fast (parallelizable) | Slower (sequential) |
| Tuning complexity | Low (mostly just `n_estimators`) | Higher (η, T, depth, subsample all interact) |
| Typical accuracy | Excellent | Slightly better in practice on many datasets |

The rule of thumb: **start with Random Forest** (fast, robust, few hyperparameters). If you need more performance, move to **Gradient Boosting** (XGBoost or LightGBM) and invest in tuning η and T. If you need the absolute maximum, **stack** both.

---

## 8. Edge Cases and Failure Modes

**Bagging:**
- If the base model has high bias (e.g., a very shallow tree), bagging doesn't fix it. You're averaging many similarly wrong models. Bias is not reduced by averaging.
- On very small datasets ($n < 100$), bootstrap samples overlap so heavily that the trees become almost identical, killing the variance-reduction benefit.
- Loses interpretability entirely — you can't inspect 500 trees.

**AdaBoost:**
- Highly sensitive to **outliers and label noise**. Mislabeled examples get their weights amplified round after round until they dominate the training signal. A single corrupt label can derail the ensemble.
- The exponential reweighting means the very early rounds' errors get exponentially emphasized in later rounds. If the first few stumps are poor (because the data is genuinely hard with weak features), the cascade compounds.

**Gradient Boosting:**
- Can overfit if $T$ is too large and $\eta$ is not small enough. Unlike Random Forest, adding more trees does eventually hurt test performance.
- Slow on large datasets if `subsample=1.0` (no row sampling) because each tree sees all $n$ examples.
- The hyperparameter search is non-trivial: η, T, max_depth, subsample, min_samples_leaf all interact. Requires cross-validation to tune properly.

**Stacking:**
- If all base models are of the same family, stacking adds no diversity.
- Data leakage risk: if OOF splitting is done carelessly (e.g., with time-series data where future data leaks into past folds), meta-learner performance in evaluation is overly optimistic.
- More complex infrastructure to maintain and deploy (multiple models, two-stage prediction).

---

## 9. When to Use Which

**Use Random Forest when:**
- You need a strong baseline fast with minimal tuning.
- Feature importance ranking matters (e.g., for biological or financial data analysis).
- You have moderate data noise and want robustness.
- Interpretability at the feature level is important.

**Use Gradient Boosting when:**
- You want maximum predictive accuracy on tabular data.
- You have clean labels (not heavily noisy).
- You have time and compute for hyperparameter search.
- The problem has many features with complex interactions (gradient boosting handles these better than linear meta-learners).

**Use AdaBoost when:**
- You want a simple, interpretable boosted model and the dataset is moderately sized.
- Binary classification with clean labels.
- Historically important to understand; in modern practice, gradient boosting is almost universally preferred over AdaBoost.

**Use Stacking when:**
- You have already trained several diverse models and want to squeeze out the last few percent of accuracy.
- Competition or high-stakes settings where accuracy is critical.
- You have enough data that the cross-validation step doesn't waste too much.

---

## 10. Industry Applications

**Kaggle Tabular Competitions.** Gradient boosting (XGBoost, LightGBM, CatBoost) wins the majority of competitions on structured tabular data. The highest-performing solutions almost always use stacking or blending on top of gradient boosted trees.

**Ad Click-Through Rate Prediction.** Facebook's 2014 paper combined gradient boosted decision trees with logistic regression in a two-stage architecture: GBDT transformed raw features into learned feature representations, then logistic regression combined them. This stacking-like architecture became a blueprint for the industry.

**Fraud Detection.** Financial institutions use Random Forests and Gradient Boosting to flag potentially fraudulent transactions. Random Forest's OOB error is especially useful here because labeled fraud data is scarce and holding out a validation set is costly.

**Medical Risk Scoring.** Random Forest is widely used in genomics and clinical settings. Its feature importance scores help medical researchers identify which biomarkers are most predictive, serving a dual role: prediction and scientific discovery.

**Autonomous Driving.** Stacked ensembles combine predictions from cameras, LIDAR, and radar pipelines. No single sensor modality is reliable in all conditions; the meta-learner learns which to trust when.

---

## 11. Practical Implementation: scikit-learn on Breast Cancer Data

The dataset is the **Breast Cancer Wisconsin (Diagnostic)** dataset — a classic benchmark built into scikit-learn. It has 569 patient samples, each described by 30 numeric features computed from a digitized image of a fine needle aspirate of a breast mass (measurements of cell nuclei: radius, texture, perimeter, area, smoothness, compactness, concavity, etc.). The task is binary: predict malignant (0) or benign (1). It is a good test bed for ensembles because it is small enough to train in seconds, has no missing values, and is slightly imbalanced (37% malignant).

### Code

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier,
                               AdaBoostClassifier,
                               GradientBoostingClassifier)
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Decision Tree  (max_depth=3)":     DecisionTreeClassifier(max_depth=3, random_state=42),
    "Decision Tree  (unpruned)":        DecisionTreeClassifier(max_depth=None, random_state=42),
    "Random Forest  (100 trees)":       RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost       (100 stumps)":      AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42),
    "Gradient Boost (100 trees, d=3)":  GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                                                    learning_rate=0.1, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)
    cv   = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"{name:<38} acc={acc*100:.2f}%  auc={auc:.4f}  cv={cv.mean()*100:.2f}%±{cv.std()*100:.2f}%")

# Feature importances from the Random Forest
rf = models["Random Forest  (100 trees)"]
importances = rf.feature_importances_
top_idx = np.argsort(importances)[::-1][:10]
for rank, i in enumerate(top_idx, 1):
    print(f"  {rank}. {data.feature_names[i]:<40} {importances[i]:.4f}")

# Accuracy as a function of number of trees
for n in [1, 5, 10, 25, 50, 100, 200]:
    rf_n  = RandomForestClassifier(n_estimators=n, random_state=42).fit(X_train, y_train)
    gb_n  = GradientBoostingClassifier(n_estimators=n, max_depth=3, learning_rate=0.1,
                                        random_state=42).fit(X_train, y_train)
    ada_n = AdaBoostClassifier(n_estimators=n, learning_rate=0.5,
                                random_state=42).fit(X_train, y_train)
    print(f"n={n:>3}  RF={accuracy_score(y_test, rf_n.predict(X_test))*100:.2f}%"
          f"  GB={accuracy_score(y_test, gb_n.predict(X_test))*100:.2f}%"
          f"  Ada={accuracy_score(y_test, ada_n.predict(X_test))*100:.2f}%")
```

### Output

```
Dataset: Breast Cancer Wisconsin (Diagnostic)
  Samples   : 569
  Features  : 30
  Classes   : malignant (0), benign (1)
  Class dist: malignant=212 (37.3%),  benign=357 (62.7%)

Train: 455 samples  |  Test: 114 samples

────────────────────────────────────────────────────────────────────────
Model                                   Test Acc  AUC-ROC    CV Acc (5-fold)
────────────────────────────────────────────────────────────────────────
Decision Tree  (max_depth=3)              93.86%   0.9446   91.91% ± 2.46%
Decision Tree  (unpruned)                 91.23%   0.9157   91.73% ± 2.42%
Random Forest  (100 trees)                95.61%   0.9937   95.61% ± 2.28%
AdaBoost       (100 stumps)               95.61%   0.9835   97.01% ± 1.53%
Gradient Boost (100 trees, d=3)           95.61%   0.9907   96.31% ± 2.10%
────────────────────────────────────────────────────────────────────────

Classification report — Gradient Boosting:
              precision    recall  f1-score   support

   malignant       0.97      0.90      0.94        42
      benign       0.95      0.99      0.97        72

    accuracy                           0.96       114

Top-10 features by Random Forest Mean Decrease in Impurity:
  Rank   Feature                                  Importance
  ──────────────────────────────────────────────────────────
  1      worst area                                   0.1400  ██████████████
  2      worst concave points                         0.1295  ████████████
  3      worst radius                                 0.0977  █████████
  4      mean concave points                          0.0909  █████████
  5      worst perimeter                              0.0722  ███████
  6      mean perimeter                               0.0696  ██████
  7      mean radius                                  0.0687  ██████
  8      mean concavity                               0.0576  █████
  9      mean area                                    0.0492  ████
  10     worst concavity                              0.0343  ███

Accuracy vs. number of estimators (test set):
       n    Random Forest    Grad Boost    AdaBoost
  ────────────────────────────────────────────────
       1           94.74%        63.16%      92.11%
       5           93.86%        93.86%      93.86%
      10           93.86%        92.98%      96.49%
      25           95.61%        92.11%      96.49%
      50           95.61%        94.74%      95.61%
     100           95.61%        95.61%      95.61%
     200           95.61%        95.61%      95.61%
```

### Reading the Code

**`train_test_split(..., stratify=y)`** — the `stratify=y` argument ensures the class ratio (37% malignant) is preserved in both train and test splits. Without it, you could get an unlucky split where one set has far fewer malignant cases, making accuracy statistics misleading.

**`cross_val_score(model, X, y, cv=5)`** — this re-trains and evaluates the model five times on different 80/20 folds of the *entire* dataset, then reports the mean and standard deviation. It is a more reliable estimate of true generalization than a single train/test split, because it averages out the luck of which examples ended up in the test set.

**`roc_auc_score(y_test, y_prob)`** — AUC-ROC measures the probability that the model ranks a random positive example above a random negative one. Unlike accuracy, it is threshold-independent: it evaluates how well the model's confidence scores *order* the examples, not just which side of 0.5 they fall on. An AUC of 1.0 is perfect; 0.5 is random.

**`predict_proba(X_test)[:, 1]`** — ensemble models produce probability estimates, not just hard labels. `predict_proba` returns a column per class; `[:, 1]` selects the probability of class 1 (benign). These soft scores are fed to `roc_auc_score` and are often more useful than the hard prediction in real applications (e.g., you might want to flag all cases with malignant probability > 0.3 for manual review, not just > 0.5).

**`rf.feature_importances_`** — after fitting, every sklearn tree-based model exposes this array: one float per feature, summing to 1. It is the Mean Decrease in Impurity (MDI): the total weighted impurity reduction attributed to that feature across all nodes in all trees.

### Reading the Results

**Compared to the single tree from the decision trees chapter.** In the previous chapter we trained a depth-3 CART tree (with `min_samples_leaf=10`) on the same Breast Cancer dataset and the same 80/20 split — it achieved **94.7% test accuracy** and **AUC-ROC 0.9835**. Here, the depth-3 tree without the leaf-size constraint gets 93.86% accuracy — slightly lower because a few small leaves are allowed to overfit. All three ensembles reach 95.61% accuracy — a modest 1-point gain — but the AUC tells a stronger story: the single tree scores 0.9835, while Random Forest reaches 0.9937. That gap means the ensemble's probability estimates are better at ranking malignant cases above benign ones, which matters when you need to tune the decision threshold rather than just report a hard label.

**The unpruned tree is worse than the depth-3 tree.** The shallow tree gets 93.86% accuracy; the unpruned one gets only 91.23%. This is the bias-variance trade-off made concrete: the unpruned tree memorizes training noise and generalizes worse. More depth does not automatically mean better test performance.

**All three ensembles tie at 95.61% accuracy** on this particular 114-sample test set. This is common — the test set is small enough that small differences in wrong predictions translate to the same rounded percentage. AUC-ROC separates them better: Random Forest (0.9937) edges out Gradient Boosting (0.9907) and AdaBoost (0.9835), meaning its confidence scores are better calibrated for ranking.

**Cross-validation tells a different story.** AdaBoost achieves 97.01% ± 1.53% across 5 folds — the highest CV accuracy and the lowest variance of the three ensembles. This is more trustworthy than the single test-set number. The low standard deviation means the model is consistently good across different random splits, not just lucky on one.

**Gradient Boosting is asymmetric in its errors.** The classification report shows precision=0.97 but recall=0.90 for malignant. In medical terms: when the model says "malignant," it is right 97% of the time (few false alarms). But it misses 10% of true malignant cases (false negatives). In cancer screening, false negatives are more dangerous than false alarms — you'd want to tune the decision threshold below 0.5 to catch more true positives, accepting more false positives in return. This is a domain decision, not an algorithmic one.

**Feature importances confirm anatomy.** The top features are all size-related ("worst area", "worst radius", "worst perimeter") and shape-related ("worst concave points", "mean concave points"). Malignant cells are larger and have more irregular, concave boundaries. The word "worst" in scikit-learn's feature names means the mean of the three largest values measured across the cell's boundary — not a label of severity. These importances align with what pathologists look for when diagnosing from slides, which is a good sanity check.

**The n_estimators table reveals each algorithm's convergence character.** Random Forest is already strong with 1 tree (94.74%) and plateaus by n=25. Gradient Boosting starts badly with 1 tree (63.16%) — because a single depth-3 tree on the initial uniform distribution barely beats a shallow heuristic — and converges slowly, needing ~100 trees to match. This reflects the fundamental difference: Random Forest trees are deep and each one can stand alone, while gradient boosting trees are shallow and accumulate corrections. AdaBoost with 10 stumps actually peaks highest at 96.49% before settling back to 95.61% at 100 — with stumps this simple and a dataset this clean, a small number of focused rounds is enough.

---

## 12. Connections and What Comes Next

Ensembles extend naturally to **neural networks**. Dropout regularization in neural nets can be interpreted as a kind of implicit bagging over all possible network subsets. Deep residual networks (ResNets) — architecturally speaking — are similar to gradient boosting: each residual block adds a correction to the running prediction.

The most important practical successor to gradient boosting is **LightGBM** (Microsoft, 2017), which uses leaf-wise tree growth (instead of depth-wise) and gradient-based one-side sampling to dramatically speed up training on large datasets. **CatBoost** (Yandex, 2018) adds native support for categorical features and ordered boosting to prevent target leakage.

If you want to understand why gradient boosting works theoretically, the paper to read is *Greedy Function Approximation: A Gradient Boosting Machine* (Friedman, 2001). For the XGBoost internals, the original paper *XGBoost: A Scalable Tree Boosting System* (Chen & Guestrin, 2016) is remarkably readable.

**Optional rabbit hole:** The theoretical framework connecting boosting to game theory — specifically the connection between AdaBoost and the multiplicative weights algorithm from online learning — is deep and beautiful. It shows that boosting's convergence guarantee comes from the same place as optimal strategies in repeated zero-sum games. Schapire's lecture notes on "Foundations of Machine Learning" cover this well.

---

## Summary

Every single model has a fundamental failure mode — too rigid (high bias) or too sensitive (high variance). Ensemble methods don't eliminate this trade-off; they exploit it by combining many imperfect models so their errors cancel rather than compound.

The three families attack the problem differently. **Bagging** trains models in parallel on bootstrap samples and averages their predictions, reducing variance without touching bias — the key is diversity, which is why deep decision trees (high-variance by nature) are the natural fit. **Boosting** trains models sequentially, each one correcting the mistakes of the previous, reducing bias by accumulating small corrections — AdaBoost does this by reweighting examples and rewarding better learners with higher model weights; Gradient Boosting generalizes this to fitting residuals directly, which works for any differentiable loss function. **Stacking** learns a meta-model to combine diverse base models, aiming to reduce both.

In practice, the two algorithms that matter most are **Random Forest** (bagging with feature subsampling, fast and hard to overfit) and **Gradient Boosting** (XGBoost, LightGBM, CatBoost — slower to train but typically more accurate on structured data). On the Breast Cancer dataset, all three ensembles improved on the single tree's AUC (0.9835 → up to 0.9937 for Random Forest), with cross-validation showing AdaBoost as the most consistent performer. The accuracy gains were modest, but the probability calibration gains were real — a reminder that accuracy at the default threshold is rarely the right thing to optimize for in deployment.
