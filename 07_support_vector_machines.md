# Support Vector Machines

**Interactive explorer:** [resources/07_support_vector_machines_interactive.html](resources/07_support_vector_machines_interactive.html)

---

## 1. Intuition and Motivation

Every classification algorithm we have studied so far finds *some* boundary that separates the classes. A decision tree splits space with axis-aligned cuts wherever impurity drops. Logistic regression places a hyperplane where the log-odds equal zero, optimizing likelihood. But both algorithms can produce many equally valid boundaries — and the question they do not answer is: **among all correct separating hyperplanes, which one should we choose?**

Support Vector Machines (SVMs) answer this with a geometric principle: choose the boundary that is **as far as possible from both classes**. That maximum-distance boundary is the most robust one. A boundary wedged close to one class is brittle — a slight perturbation to the data or a new nearby test point can easily be misclassified. The boundary positioned equidistantly between both classes has the most room to be wrong and still classify correctly.

This idea is called **margin maximization**, and it turns out to have a clean mathematical formulation that also reveals *why* it generalizes well: Vapnik's margin theory shows that larger margins correspond to simpler hypotheses in a way that controls generalization error, even in high dimensions.

---

## 2. Setup and Notation

We work with binary classification. Labels are $y \in \{-1, +1\}$ (not $\{0, 1\}$ — the signed convention simplifies the margin constraints).

A **hyperplane** in $\mathbb{R}^d$ is:
$$w^T x + b = 0$$

where $w \in \mathbb{R}^d$ is the **weight vector** (perpendicular to the hyperplane — its direction determines the hyperplane's orientation) and $b \in \mathbb{R}$ is the **bias** (shifts the hyperplane parallel to itself).

The **signed distance** from point $x$ to this hyperplane is:
$$\text{dist}(x) = \frac{w^T x + b}{\|w\|}$$

For a correctly classified point with label $y$, the product $y \cdot \frac{w^T x + b}{\|w\|}$ is positive (both have the same sign). The **functional margin** of point $i$ is $y_i(w^T x_i + b)$, and the **geometric margin** (the actual Euclidean distance) is $\frac{y_i(w^T x_i + b)}{\|w\|}$.

The margin of the entire dataset is the distance to the *closest* point:
$$\gamma = \min_i \frac{y_i(w^T x_i + b)}{\|w\|}$$

Our goal: choose $w$ and $b$ to maximize $\gamma$.

---

## 3. Hard-Margin SVM

"Hard margin" means the data is assumed **linearly separable** — a hyperplane can perfectly divide both classes with zero misclassifications.

### Canonical scaling

The margin expression $\frac{y_i(w^T x_i + b)}{\|w\|}$ has a degree of freedom: scaling $w$ and $b$ by any positive constant $c$ gives the same hyperplane but changes $\|w\|$. We exploit this freedom to fix the scale: we require that for the closest points (the **support vectors**), the functional margin equals exactly 1:

$$y_i(w^T x_i + b) = 1 \quad \text{for the support vectors}$$

With this convention, all other points satisfy:
$$y_i(w^T x_i + b) \geq 1 \quad \forall i$$

The geometric margin becomes $\frac{1}{\|w\|}$, and the total width between the two **margin hyperplanes** ($w^T x + b = +1$ and $w^T x + b = -1$) is $\frac{2}{\|w\|}$.

Why $\frac{2}{\|w\|}$? The distance between two parallel planes $w^T x + b = c_1$ and $w^T x + b = c_2$ is $\frac{|c_1 - c_2|}{\|w\|} = \frac{2}{\|w\|}$.

### Primal optimization problem

Maximize $\frac{2}{\|w\|}$, equivalently minimize $\frac{1}{2}\|w\|^2$ (squaring is monotone; the $\frac{1}{2}$ simplifies derivatives later):

$$\min_{w, b} \frac{1}{2}\|w\|^2 \qquad \text{subject to} \quad y_i(w^T x_i + b) \geq 1 \quad \forall i = 1, \ldots, n$$

This is a **convex quadratic program (QP)**: the objective is quadratic in $w$, the constraints are linear. Convex QPs have a unique global minimum — no local minima to worry about.

### Lagrangian duality

We solve via **Lagrange multipliers**. For each constraint $y_i(w^T x_i + b) - 1 \geq 0$, introduce $\alpha_i \geq 0$ (the multiplier for constraint $i$). The **Lagrangian** is:

$$L(w, b, \alpha) = \frac{1}{2}\|w\|^2 - \sum_{i=1}^n \alpha_i \bigl[y_i(w^T x_i + b) - 1\bigr]$$

Why subtract? For inequality constraints $g_i \geq 0$, the Lagrangian is $f - \sum \alpha_i g_i$. At a saddle point, we minimize $L$ over $(w, b)$ and maximize over $\alpha \geq 0$. When a constraint is satisfied with slack ($g_i > 0$), the multiplier is driven to zero; when the constraint is tight ($g_i = 0$), the multiplier can be positive.

**Step 1 — Minimize over $w$:** set $\frac{\partial L}{\partial w} = 0$:

$$w - \sum_{i=1}^n \alpha_i y_i x_i = 0 \quad \Longrightarrow \quad \boxed{w = \sum_{i=1}^n \alpha_i y_i x_i}$$

The weight vector is a weighted combination of training points, weighted by $\alpha_i y_i$. Points with $\alpha_i = 0$ contribute nothing to $w$.

**Step 2 — Minimize over $b$:** set $\frac{\partial L}{\partial b} = 0$:

$$\sum_{i=1}^n \alpha_i y_i = 0$$

**Step 3 — Substitute back** to eliminate $w$ and $b$ from $L$. Substituting $w = \sum_j \alpha_j y_j x_j$:

$$\frac{1}{2}\|w\|^2 = \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^T x_j$$

$$\sum_i \alpha_i y_i (w^T x_i + b) = \sum_i \alpha_i y_i w^T x_i + b \underbrace{\sum_i \alpha_i y_i}_{=0} = \sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^T x_j$$

So $L$ becomes:

$$L_\text{dual} = \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j x_i^T x_j - \sum_{i,j}\alpha_i\alpha_j y_i y_j x_i^T x_j + \sum_i \alpha_i = \sum_i \alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j x_i^T x_j$$

The **dual problem** is:

$$\max_{\alpha} \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j \, x_i^T x_j$$

subject to $\alpha_i \geq 0$ for all $i$ and $\sum_{i=1}^n \alpha_i y_i = 0$.

**Why prefer the dual?** Two reasons. First, the dual only involves data through inner products $x_i^T x_j$ — this is the hook the kernel trick will exploit. Second, for many datasets only a small fraction of points are support vectors (non-zero $\alpha_i$), so the effective problem is small.

### KKT complementary slackness

The **KKT conditions** for this constrained problem include:

$$\alpha_i \bigl[y_i(w^T x_i + b) - 1\bigr] = 0 \quad \forall i$$

So for each point exactly one of two things is true:

- $\alpha_i = 0$: the point is outside the margin ($y_i(w^T x_i + b) > 1$) and contributes nothing to $w$.
- $y_i(w^T x_i + b) = 1$: the point lies exactly on the margin boundary. It may have $\alpha_i > 0$. These are the **support vectors**.

After solving the dual, we recover $b$ from any support vector $k$ (where $\alpha_k > 0$):

$$b = y_k - w^T x_k$$

In practice, average over all support vectors for numerical stability.

**Prediction** on a new point $x_\text{new}$:

$$\hat{y} = \text{sign}\!\left(\sum_{i \,:\, \alpha_i > 0} \alpha_i y_i \, x_i^T x_\text{new} + b\right)$$

Only support vectors participate. The rest of the training set vanishes.

---

## 4. Worked Example

Let's solve a 4-point SVM by hand and verify every step.

**Dataset:**

| $i$ | $x_i$ | $y_i$ |
|---|---|---|
| 1 | $(1,\; 1)$ | $+1$ |
| 2 | $(1,\; -1)$ | $+1$ |
| 3 | $(-1,\; 1)$ | $-1$ |
| 4 | $(-1,\; -1)$ | $-1$ |

Points 1 and 2 are the positive class (right half-plane); points 3 and 4 are negative (left half-plane). By symmetry, the optimal boundary is the $y$-axis.

**Step 1: Compute all pairwise $y_i y_j x_i^T x_j$.**

The inner products:

| Pair $(i, j)$ | $x_i^T x_j$ | $y_i y_j$ | $y_i y_j x_i^T x_j$ |
|---|---|---|---|
| $(1,1)$ | $1^2 + 1^2 = 2$ | $+1$ | $2$ |
| $(1,2)$ | $1{\cdot}1 + 1{\cdot}(-1) = 0$ | $+1$ | $0$ |
| $(1,3)$ | $1{\cdot}(-1) + 1{\cdot}1 = 0$ | $-1$ | $0$ |
| $(1,4)$ | $1{\cdot}(-1) + 1{\cdot}(-1) = -2$ | $-1$ | $2$ |
| $(2,2)$ | $1^2 + (-1)^2 = 2$ | $+1$ | $2$ |
| $(2,3)$ | $1{\cdot}(-1)+(-1){\cdot}1=-2$ | $-1$ | $2$ |
| $(2,4)$ | $1{\cdot}(-1)+(-1){\cdot}(-1)=0$ | $-1$ | $0$ |
| $(3,3)$ | $(-1)^2+1^2 = 2$ | $+1$ | $2$ |
| $(3,4)$ | $(-1)(-1)+1{\cdot}(-1)=0$ | $+1$ | $0$ |
| $(4,4)$ | $(-1)^2+(-1)^2=2$ | $+1$ | $2$ |

**Step 2: Exploit symmetry.**

All four points are equidistant from the $y$-axis. By symmetry, the optimal solution has $\alpha_1 = \alpha_2 = \alpha_3 = \alpha_4 = \alpha$.

Check the constraint: $\sum_i \alpha_i y_i = \alpha(+1+1-1-1) = 0$. ✓

**Step 3: Compute the quadratic form.**

$\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^T x_j = \alpha^2 \sum_{i,j} y_i y_j x_i^T x_j$

Summing all 16 entries from the table (each off-diagonal pair counted twice, since $(i,j)$ and $(j,i)$ both appear):
- Diagonal: $2+2+2+2 = 8$
- Off-diagonal unique pairs: $(1,2)=0,\; (1,3)=0,\; (1,4)=2,\; (2,3)=2,\; (2,4)=0,\; (3,4)=0$, sum $= 4$, times $2 = 8$

Total: $8 + 8 = 16$.

So the quadratic form is $16\alpha^2$.

**Step 4: Solve the dual.**

$$\max_\alpha \; 4\alpha - \frac{1}{2}(16\alpha^2) = 4\alpha - 8\alpha^2$$

Taking the derivative and setting to zero: $4 - 16\alpha = 0 \Rightarrow \alpha = \frac{1}{4}$.

**Step 5: Recover $w$.**

$$w = \sum_i \alpha_i y_i x_i = \frac{1}{4}\bigl[(+1)(1,1) + (+1)(1,-1) + (-1)(-1,1) + (-1)(-1,-1)\bigr]$$

$$= \frac{1}{4}\bigl[(1,1)+(1,-1)+(1,-1)+(1,1)\bigr] = \frac{1}{4}(4, 0) = (1, 0)$$

**Step 6: Recover $b$.**

Using support vector $x_1 = (1,1)$, $y_1 = +1$:

$$+1 \cdot (1{\cdot}1 + 0{\cdot}1 + b) = 1 \;\Rightarrow\; 1 + b = 1 \;\Rightarrow\; b = 0$$

**Result:**
- Decision boundary: $x_1 = 0$ (the $y$-axis). ✓
- $\|w\| = 1$, so the margin is $\frac{2}{\|w\|} = 2$. All four points sit at distance 1 from the boundary.
- All four points are support vectors ($\alpha = \frac{1}{4} > 0$).

**Verify classification:** new point $x = (0.5, 0)$:

$$\hat{y} = \text{sign}(1{\cdot}0.5 + 0{\cdot}0 + 0) = \text{sign}(0.5) = +1 \;\checkmark$$

---

## 5. Soft-Margin SVM

The hard-margin SVM fails when data is not linearly separable (the dual has no feasible $\alpha$). Even for separable data, one outlier can catastrophically shift the margin. The **soft-margin SVM** allows some points to violate the margin constraint — at a cost.

### Slack variables

Introduce $\xi_i \geq 0$ (**slack variables**), one per training point, measuring the degree of margin violation:

- $\xi_i = 0$: correctly classified and outside the margin
- $0 < \xi_i \leq 1$: inside the margin but on the correct side of the hyperplane
- $\xi_i > 1$: misclassified (crossed the hyperplane to the wrong side)

The relaxed constraint: $y_i(w^T x_i + b) \geq 1 - \xi_i$

The modified objective penalizes large slacks:

$$\min_{w, b, \xi} \;\frac{1}{2}\|w\|^2 + C\sum_{i=1}^n \xi_i \qquad \text{subject to}\quad y_i(w^T x_i + b) \geq 1-\xi_i, \quad \xi_i \geq 0$$

**The hyperparameter $C > 0$** controls the bias-variance trade-off:

| $C$ value | Penalty on violations | Effect |
|---|---|---|
| Large $C$ | Heavy | Few allowed violations → small margin → risk of overfitting |
| Small $C$ | Mild | Many allowed violations → wide margin → risk of underfitting |

### Dual of the soft-margin SVM

The Lagrangian derivation proceeds identically to the hard-margin case. The only change in the dual is the upper bound on $\alpha_i$:

$$\max_{\alpha} \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j \, x_i^T x_j \qquad \text{s.t.} \quad 0 \leq \alpha_i \leq C, \quad \sum_i \alpha_i y_i = 0$$

The box constraint $\alpha_i \leq C$ is where $C$ enters. Points with $\alpha_i = C$ are those inside or on the wrong side of the margin — they are "clamped" and have $\xi_i > 0$.

### Three zones of points

After solving the dual, every training point falls into exactly one zone:

| Condition | $\alpha_i$ | $\xi_i$ | Interpretation |
|---|---|---|---|
| $y_i(w^T x_i + b) > 1$ | $0$ | $0$ | Correctly outside margin — not a support vector |
| $y_i(w^T x_i + b) = 1$ | $0 < \alpha_i < C$ | $0$ | Exactly on margin — **margin support vector** |
| $y_i(w^T x_i + b) < 1$ | $\alpha_i = C$ | $\xi_i > 0$ | Inside margin or wrong side — **non-margin support vector** |

### Connection to hinge loss

The soft-margin objective can be rewritten as:

$$\min_w \;\frac{1}{n}\sum_{i=1}^n \underbrace{\max(0,\; 1 - y_i(w^T x_i + b))}_{\text{hinge loss}} + \frac{1}{2C}\|w\|^2$$

$\max(0, 1-z)$ — called **hinge loss** — is zero when a point is correctly classified with margin $\geq 1$ (safe zone), and grows linearly when the margin is violated. This places SVM within the general framework of **regularized empirical risk minimization**, alongside logistic regression (log loss) and ridge regression (squared loss).

The hinge loss has a critical property: it is zero for correctly classified points with sufficient margin. This is why only support vectors matter — all other points have zero gradient contribution.

---

## 6. The Kernel Trick

So far we have found linear decision boundaries. Many real problems require nonlinear ones. The **kernel trick** extends SVM to nonlinear boundaries — without ever explicitly constructing nonlinear features.

### The key observation

Look at the dual and the prediction rule:

$$\text{Dual: }\quad \sum_i \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j \underbrace{x_i^T x_j}_{\text{inner product}}$$

$$\text{Predict: }\quad \text{sign}\!\left(\sum_i \alpha_i y_i \underbrace{x_i^T x_\text{new}}_{\text{inner product}} + b\right)$$

Data appears **only through inner products**. Now suppose we map each point $x$ into a higher-dimensional space via a feature map $\phi(x)$. The SVM in that space would use $\phi(x_i)^T \phi(x_j)$.

If we define a **kernel function**:
$$K(x, z) = \phi(x)^T \phi(z)$$

then we can replace every $x_i^T x_j$ with $K(x_i, x_j)$ in the dual and in prediction. The SVM never needs to compute $\phi(x)$ explicitly — it only calls $K$.

### Why is this remarkable?

The feature map $\phi$ can be infinite-dimensional. The RBF kernel corresponds to an infinite-dimensional feature space (all polynomial orders), yet $K(x, z) = e^{-\gamma\|x-z\|^2}$ is computed in $O(d)$ time. We get infinite-dimensional linear SVMs for the price of a dot product.

### Common kernels

**Linear kernel:**
$$K(x, z) = x^T z$$

Equivalent to the original SVM. No feature map needed. Use when data is approximately linearly separable (especially text, where $d$ is already huge).

---

**Polynomial kernel:**
$$K(x, z) = (x^T z + c)^k$$

where $c \geq 0$ is a free term and $k \geq 1$ is the degree. This implicitly computes all monomials up to degree $k$.

Example: $d=2$, $k=2$, $c=1$. Expand $(x_1 z_1 + x_2 z_2 + 1)^2$:

$$= x_1^2 z_1^2 + x_2^2 z_2^2 + 1 + 2x_1 x_2 z_1 z_2 + 2x_1 z_1 + 2x_2 z_2$$

This equals $\phi(x)^T \phi(z)$ where $\phi(x) = (x_1^2,\; x_2^2,\; 1,\; \sqrt{2}x_1 x_2,\; \sqrt{2}x_1,\; \sqrt{2}x_2)^T$ — a 6-dimensional map, computed in $O(d)$ via $K$.

---

**Radial Basis Function (RBF) / Gaussian kernel:**
$$K(x, z) = \exp\!\left(-\gamma \|x - z\|^2\right)$$

where $\gamma > 0$ controls the "width" of the Gaussian. This kernel corresponds to an *infinite-dimensional* polynomial expansion (Taylor-expand the exponential). It measures **similarity by distance**: $K \approx 1$ for nearby points, $K \approx 0$ for distant points.

| $\gamma$ | Kernel width | Decision boundary | Risk |
|---|---|---|---|
| Large | Narrow | Complex, wiggly | Overfitting |
| Small | Wide | Smooth | Underfitting |

The RBF kernel is the default choice when the boundary is nonlinear.

**Two hyperparameters interact:** $C$ controls how many violations are allowed; $\gamma$ controls the shape of the boundary. Tune both jointly with cross-validation (e.g., grid search over $C \in \{0.01, 0.1, 1, 10, 100\}$ and $\gamma \in \{0.001, 0.01, 0.1, 1\}$).

---

### Validity: Mercer's theorem

Not every function can be a kernel. $K$ is a valid kernel if and only if for any finite set of points $\{x_1, \ldots, x_n\}$, the $n \times n$ matrix $K_{ij} = K(x_i, x_j)$ is **positive semi-definite**. This guarantees the dual objective is convex and has a unique maximum.

---

## 7. Mechanics: The SMO Algorithm

The dual QP has $n$ variables. General-purpose solvers are $O(n^3)$ in memory and time — infeasible for $n > 10^4$. In practice, **Sequential Minimal Optimization (SMO)** (Platt, 1998) is used.

SMO selects **two** $\alpha$ variables at each step, optimizes them analytically while holding all others fixed, and repeats until convergence. Why two? The constraint $\sum_i \alpha_i y_i = 0$ means a single $\alpha_i$ cannot be updated alone while preserving feasibility — but a pair can be adjusted jointly. With two variables, the sub-problem reduces to a scalar quadratic in one variable, which has a closed-form solution.

SMO's convergence is $O(n^2)$ in the worst case but much faster in practice due to heuristics for choosing which pair to update. Scikit-learn's `SVC` is a C++ implementation of LIBSVM, which uses SMO.

---

## 8. Multi-Class SVM

SVMs are inherently binary. For $k > 2$ classes, two strategies exist:

**One-vs-Rest (OvR):** Train $k$ classifiers, one per class. Classifier $j$ treats class $j$ as $+1$ and all others as $-1$. Predict the class with the highest decision value $w_j^T x + b_j$. Requires solving $k$ QPs.

**One-vs-One (OvO):** Train $\binom{k}{2}$ classifiers, one for each pair of classes. Predict by majority vote across all binary classifiers. Each QP is smaller (only the two classes' data), and the method is generally more accurate. For $k=10$, this means 45 classifiers.

Scikit-learn's `SVC` uses OvO by default.

---

## 9. Support Vector Regression (SVR)

SVM ideas extend naturally to regression. In **$\epsilon$-SVR**, we allow predictions within a tube of width $\epsilon$ around the true value to have zero loss. Outside the tube, loss grows linearly:

$$\text{loss}_i = \max(0,\; |y_i - \hat{y}_i| - \epsilon)$$

This is **$\epsilon$-insensitive loss**. Predictions within $\epsilon$ incur no penalty — we accept small errors for free. The result is again sparse: only points outside (or on the boundary of) the tube become support vectors.

The two hyperparameters are $C$ (penalizes large deviations beyond $\epsilon$) and $\epsilon$ itself (the free-error zone width).

---

## 10. Edge Cases and Failure Modes

**Features not scaled.** SVM computes norms and dot products. A feature measured in dollars ($\sim 10^5$) will dominate one measured in meters ($\sim 1$). The kernel "sees" only the large feature. **Always standardize** (zero mean, unit variance) before fitting any kernel SVM.

**Data not linearly separable with too small $C$.** The model underfits — the margin is forced wide, accepting many violations. Symptoms: high training error, many support vectors (nearly all points). Fix: increase $C$ or switch to a nonlinear kernel.

**RBF with large $\gamma$.** The boundary memorizes training points — each point creates its own "island." Training accuracy is near-perfect; test accuracy collapses. This is classic overfitting. Fix: reduce $\gamma$ or tune jointly with $C$ via cross-validation.

**Large $n$.** The kernel matrix $K_{ij}$ requires $O(n^2)$ space and $O(n^2)$ kernel evaluations per SMO iteration. For $n > 10^5$, standard SVM is too slow and too memory-hungry. Use `LinearSVC` (which avoids the kernel matrix entirely) or switch to gradient boosting / neural networks.

**Probabilistic outputs.** Standard SVM outputs a decision score, not a probability. Scikit-learn offers **Platt scaling** (`probability=True`): fits a sigmoid on SVM scores using an additional cross-validation step. This is an approximation and adds training time. If calibrated probabilities matter, logistic regression is usually more appropriate.

**Multiclass with many classes.** OvO creates $O(k^2)$ classifiers. For $k = 100$, that's 4950 SVMs. Training cost explodes. Consider `LinearSVC` with OvR (much faster) or a neural network.

---

## 11. SVM vs. Logistic Regression

| Property | SVM | Logistic Regression |
|---|---|---|
| Objective | Maximize geometric margin | Maximize likelihood |
| Loss function | Hinge loss | Log loss (cross-entropy) |
| Output | Decision score (unbounded) | Probability in $(0, 1)$ |
| Solution sparsity | Only support vectors matter | All points matter |
| Kernelization | Yes, via kernel trick | Not naturally |
| Training speed (large $n$) | Slow — $O(n^2)$ or worse | Fast — $O(n)$ per step |
| High-dimensional input | Effective (text, genomics) | Effective with regularization |
| When probabilities needed | Poor (Platt scaling is approximate) | Natural |

In practice with proper regularization, both achieve similar accuracy on linearly separable problems. The key differentiators:
- Need calibrated probabilities → logistic regression
- Nonlinear boundary with moderate $n$ → kernel SVM
- Very large $n$, nonlinear → gradient boosting or neural networks
- Text classification (linear, very high-dimensional) → `LinearSVC` or logistic regression

---

## 12. Practical Implementation

A full example comparing kernels on the breast cancer dataset (569 samples, 30 features, binary):

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize: SVM uses distances. Unscaled features give wrong distances.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)     # use fit from train only — no data leakage

kernels = {
    "Linear  (C=1)":      SVC(kernel="linear", C=1.0, random_state=42),
    "RBF     (C=1, γ=scale)": SVC(kernel="rbf",  C=1.0, gamma="scale", random_state=42),
    "Poly d=3 (C=1)":     SVC(kernel="poly",  degree=3, C=1.0, random_state=42),
}

for name, clf in kernels.items():
    clf.fit(X_train, y_train)
    acc  = accuracy_score(y_test, clf.predict(X_test))
    # decision_function returns signed distance to hyperplane — a continuous ranking
    # score that roc_auc_score can use directly, no Platt scaling needed
    auc  = roc_auc_score(y_test, clf.decision_function(X_test))
    n_sv = clf.n_support_.sum()
    print(f"{name}: accuracy={acc:.4f}  auc={auc:.4f}  support_vectors={n_sv}/{len(X_train)}")

# Detailed report for RBF
rbf = kernels["RBF     (C=1, γ=scale)"]
print("\nDetailed report — RBF kernel:")
print(classification_report(y_test, rbf.predict(X_test),
                             target_names=load_breast_cancer().target_names))

# Effect of C on support vector count and accuracy
print("Effect of C (RBF, gamma='scale'):")
for C in [0.01, 0.1, 1, 10, 100]:
    clf = SVC(kernel="rbf", C=C, gamma="scale", random_state=42)
    clf.fit(X_train, y_train)
    acc  = accuracy_score(y_test, clf.predict(X_test))
    n_sv = clf.n_support_.sum()
    print(f"  C={C:6.2f}:  accuracy={acc:.4f}  support_vectors={n_sv}")
```

**Output:**
```
Linear  (C=1):          accuracy=0.9737  auc=0.9974  support_vectors=57/455
RBF     (C=1, γ=scale): accuracy=0.9825  auc=0.9988  support_vectors=83/455
Poly d=3 (C=1):         accuracy=0.9737  auc=0.9962  support_vectors=75/455

Detailed report — RBF kernel:
              precision    recall  f1-score   support

   malignant       0.97      0.98      0.98        42
      benign       0.99      0.98      0.99        72

    accuracy                           0.98       114

Effect of C (RBF, gamma='scale'):
  C=  0.01:  accuracy=0.9386  support_vectors=253
  C=  0.10:  accuracy=0.9737  support_vectors=124
  C=  1.00:  accuracy=0.9825  support_vectors=83
  C= 10.00:  accuracy=0.9825  support_vectors=55
  C=100.00:  accuracy=0.9737  support_vectors=44
```

**Reading the output:**

**Kernel comparison.** RBF (98.3%) slightly outperforms linear and polynomial (97.4%), suggesting a mildly nonlinear boundary. The margin is small — all three are competitive because breast cancer features are well-behaved after scaling.

**Support vector sparsity.** Linear SVM uses only 57 of 455 training points (12.5%). The remaining 87.5% of training data is irrelevant at prediction time — they lie outside the margin and have $\alpha_i = 0$. This sparsity is SVM's signature and makes prediction fast even for large feature spaces.

**Effect of $C$.** As $C$ grows from 0.01 to 100:
- Support vectors drop from 253 (56%) to 44 (10%) — the model accepts fewer violations, so fewer points need to be tracked.
- Accuracy peaks at $C = 1$–$10$ (98.3%) then drops slightly at $C = 100$ (97.4%) — the very tight margin begins to overfit.
- At $C = 0.01$ (93.9%), the model accepts so many violations that the boundary is too crude to capture the pattern.

**Scaling matters.** Without `StandardScaler`, features range from $\sim 0.006$ (smoothness) to $\sim 2500$ (worst area). The kernel distance is dominated by worst area, and the SVM essentially ignores all other features. Always scale.

### Comparison with a single decision tree

The decision tree chapter used the **identical dataset and split** (Wisconsin Breast Cancer, `random_state=42`, `stratify=y`), so the numbers are directly comparable:

| Model | Test accuracy | AUC-ROC | Notes |
|---|---|---|---|
| Decision Tree (max_depth=3) | 0.947 | 0.9835 | 7 leaf nodes, fully readable rules |
| Linear SVM (C=1) | 0.974 | 0.9974 | 57 support vectors (12.5% of train) |
| Polynomial SVM d=3 (C=1) | 0.974 | 0.9962 | 75 support vectors |
| **RBF SVM (C=1)** | **0.983** | **0.9988** | 83 support vectors |

A few things stand out:

**Accuracy.** The best SVM (RBF, 98.3%) improves on the tree (94.7%) by 3.6 percentage points — about 4 additional correct diagnoses on the 114-point test set. That gap is meaningful in a medical context.

**Why the tree underperforms here.** The tree makes hard, axis-aligned cuts in feature space. The true decision boundary in this 30-dimensional space is smooth — a shallow tree can only approximate it coarsely. The RBF kernel implicitly finds a smooth infinite-dimensional boundary that fits the geometry better.

**AUC tells a clearer story.** All three SVMs substantially outscore the tree on AUC (0.996–0.999 vs. 0.9835). The reason: AUC measures ranking quality, not just threshold accuracy. The SVM's `decision_function` output is a continuous signed distance — it spreads the test points across a wide score range and separates the classes almost perfectly. The tree, by contrast, assigns every sample in a given leaf the same probability (the leaf's class fraction), so with only 7 leaves it produces at most 7 distinct scores. That coarse ranking ceiling caps its AUC regardless of how accurately the tree classifies.

**The tree wins on interpretability.** The tree's rules (`if worst radius > 16.80 and worst texture > 19.39 → malignant`) can be read and verified by a clinician. The SVM's decision is a weighted sum of 83 support vectors — opaque.

**Bottom line:** when you need a quick, interpretable baseline, a shallow tree (depth 3–5) is hard to beat. When you need maximum accuracy and can tolerate a black-box model, a kernel SVM (or ensemble) is the upgrade.

---

## 13. Industry Applications

**Text classification.** SVMs with linear or polynomial kernels dominated text classification (spam, sentiment, topic) before neural networks. Text is very high-dimensional (one feature per word) but sparse — inner products are cheap, and the data is often approximately linearly separable after TF-IDF weighting.

**Bioinformatics.** SVMs with string kernels classify protein sequences by comparing subsequence counts without an explicit feature vector. Kernel SVMs were the state of the art in gene expression classification and cancer subtype identification before deep learning.

**Image recognition (pre-deep-learning).** Histogram of Oriented Gradients (HOG) features + linear SVM was the leading pedestrian detection algorithm (Dalal & Triggs, 2005). The deformable parts model extended this to general object detection.

**Anomaly detection.** One-Class SVM learns a boundary around normal data; points outside are anomalies. Used in network intrusion detection and manufacturing quality control.

---

## 14. Summary

Support Vector Machines find the **maximum-margin hyperplane** — the decision boundary farthest from both classes. The core ideas:

1. **Margin maximization** converts to minimizing $\frac{1}{2}\|w\|^2$ subject to $y_i(w^T x_i + b) \geq 1$ — a convex QP with a unique solution.

2. **Lagrangian duality** rewrites the problem as a dual that depends on data only through inner products $x_i^T x_j$, and reveals that **support vectors** (with $\alpha_i > 0$) are the only training points that determine the boundary.

3. **Soft margin** ($C$ parameter) relaxes the constraints via slack variables, enabling non-separable data and trading margin width for classification accuracy.

4. **Kernel trick**: replacing $x_i^T x_j$ with $K(x_i, x_j)$ implicitly maps data to a (possibly infinite-dimensional) feature space, enabling nonlinear boundaries at the cost of a dot product evaluation. RBF kernel $K(x,z) = e^{-\gamma\|x-z\|^2}$ is the most broadly useful.

5. **Sparsity**: only support vectors have non-zero $\alpha_i$ and influence the decision boundary. For well-separated classes, this can be a tiny fraction of the training set.

**When to use SVMs:** small-to-medium datasets ($n \lesssim 10^5$), high-dimensional features (text, genomics), or problems with a nonlinear boundary where $n$ is small enough for kernel methods. Scale features always. For $n > 10^5$ or real-time training, prefer gradient boosting or neural networks.

---

### Optional Rabbit Holes

- **Statistical learning theory / VC dimension**: Vapnik's formal proof that margin maximization controls generalization error, independent of dimensionality. The foundation for why SVMs work.
- **Gaussian Processes**: use the exact same kernel machinery as SVMs, but for probabilistic Bayesian regression and classification instead of margin maximization.
- **Kernel methods broadly**: kernel PCA, kernel k-means, kernel Fisher discriminant — the kernel trick applies wherever an algorithm can be written in terms of inner products.
- **Structural SVMs**: extend the margin idea to structured prediction (sequences, trees, graphs) — the dominant approach in NLP before neural networks.
