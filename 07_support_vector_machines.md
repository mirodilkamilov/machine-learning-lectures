# Support Vector Machines

**Interactive explorer:** [resources/07_support_vector_machines_interactive.html](resources/07_support_vector_machines_interactive.html)

---

## 1. Intuition and Motivation

Imagine you are laying down a road that separates two neighbourhoods — call them the blue houses and the red houses — and your only rule is that no house may stand on the tarmac. There are infinitely many roads you could draw that keep all the blue houses on one side and all the red houses on the other. Which one is best? A flimsy goat-track that skims right past someone's front door is a bad separator: nudge that house an inch and it is suddenly on the wrong side. The robust choice is the **widest avenue you can pave** — the road that pushes itself as far as possible from the nearest house on either side, leaving the most clearance. The houses that end up touching the edge of that avenue are the ones that actually decided where it goes; every house deep inside its own neighbourhood is irrelevant. That single idea — *separate the classes with the widest possible empty corridor, and let only the borderline points determine it* — is the entire soul of a Support Vector Machine (SVM).

Let me name the pieces now, in plain English, before any symbols arrive. The **decision boundary** is the centre-line of the road — the surface that assigns one class on its left and the other on its right. The **margin** is the width of the empty corridor on either side of that line, the clearance to the closest training points. The **support vectors** are exactly those closest points that touch the edge of the corridor and hold it in place. An SVM is the classifier that chooses its boundary to make that margin as wide as possible. The bet behind this — which we will justify properly in Section 6 — is that the widest-corridor boundary is the one most likely to generalize to new data it has never seen.

**But why invent this when we already have logistic regression, the perceptron, k-NN, and decision trees?** Each of those leaves a specific gap that the maximum-margin idea fills.

The *perceptron* (the ancestor of all linear classifiers) stops the moment it finds *any* line that separates the training data. If the data is separable there are infinitely many such lines, and the perceptron returns whichever one it happened to stumble into — possibly one that grazes the data and generalizes terribly. It has no notion that some separating lines are safer than others. The SVM keeps going past "merely separates" all the way to "separates with maximum clearance," singling out one canonical, best-justified boundary from the infinite menu.

*Logistic regression* does better — it places its boundary using all the points and yields calibrated probabilities — but it is driven by *every* point, including ones far from the boundary, and on cleanly separable data its optimization famously runs off to infinity (it keeps increasing its weights to make the probabilities ever more confident, and never settles). It also has no built-in way to bend a straight boundary around curved class shapes without you hand-crafting polynomial features. The SVM fixes the first problem by depending only on the borderline support vectors, and the second through the **kernel trick** (Section 7), which bends the boundary into arbitrarily complex shapes *without* ever materializing the extra features.

*k-Nearest Neighbours* draws beautifully flexible boundaries but must store the entire training set and search it at prediction time, and it drowns in high dimensions. The SVM compresses its decision into a handful of support vectors and a weight vector, predicting in time that depends only on that handful, not the whole dataset.

*Decision trees and their ensembles* carve the space into axis-aligned boxes; they handle interactions and mixed feature types gracefully but produce blocky, staircase boundaries and, as single trees, are high-variance. The SVM instead produces a single smooth boundary with a strong geometric guarantee of robustness, and tends to shine precisely where trees struggle: dense, continuous, moderate-dimensional data where the true boundary is smooth.

The price the SVM pays is that the clean "widest road" story only works perfectly when the classes can in fact be separated. Real data overlaps, so we will need to soften the rule to allow a few houses onto the tarmac for a penalty (the **soft margin**, Section 6). And the boundary is fundamentally about geometry and distances, which means SVMs care a great deal about feature scaling and do not natively output probabilities. With those caveats flagged, let us build the machine from the geometry up.

---

## 2. Background: Hyperplanes, Margins, and the Sign Rule

Before we can talk about the *widest* separating surface, we need to nail down what the separating surface *is* and how to measure distance to it. Everything in the chapter is bookkeeping on top of this one piece of geometry.

A **hyperplane** is the flat boundary an SVM draws. In two dimensions it is a line; in three a plane; in $d$ dimensions a flat $(d{-}1)$-dimensional sheet. Whatever the dimension, it is written as the set of points $\mathbf{x}$ satisfying

$$\mathbf{w}^\top \mathbf{x} + b = 0$$

Here $\mathbf{x} = (x_1, \ldots, x_d)$ is a point (the feature vector of one example), $\mathbf{w} = (w_1, \ldots, w_d)$ is the **weight vector**, and $b$ is a scalar called the **bias** (or intercept). The expression $\mathbf{w}^\top \mathbf{x} = \sum_{j=1}^d w_j x_j$ is the dot product of $\mathbf{w}$ and $\mathbf{x}$. *In words:* the hyperplane is the collection of all points whose weighted feature-sum hits exactly the threshold $-b$.

Two facts about this equation do all the work. First, the vector $\mathbf{w}$ is **perpendicular (normal) to the hyperplane** — it points in the direction that crosses the boundary most steeply. Second, the signed quantity $\mathbf{w}^\top \mathbf{x} + b$ tells you which side of the boundary a point is on, and how far: it is positive on the side $\mathbf{w}$ points toward, negative on the other, and exactly zero on the boundary. So we classify by reading off that sign:

$$\hat{y} = \operatorname{sign}\!\left(\mathbf{w}^\top \mathbf{x} + b\right)$$

*In words:* compute the weighted sum plus bias; if it comes out positive call the point class $+1$, if negative class $-1$. We deliberately label the two classes $y \in \{-1, +1\}$ rather than $\{0, 1\}$ — this is the convention that makes the algebra below click together, because it lets us fuse "correct side" and "which class" into one product.

### Functional margin versus geometric margin

We need a number for "how far is a point from the boundary, and is it on the correct side?" There are two versions, and keeping them straight is essential.

The **functional margin** of a training example $(\mathbf{x}_i, y_i)$ is

$$\hat{\gamma}_i = y_i\,(\mathbf{w}^\top \mathbf{x}_i + b)$$

*In words:* take the signed score $\mathbf{w}^\top \mathbf{x}_i + b$ and multiply it by the true label $y_i$. The point is **correctly classified exactly when this product is positive**, because a positive-class point ($y_i = +1$) ought to have a positive score and a negative-class point ($y_i = -1$) a negative score — either way the product comes out positive. A larger functional margin means "correct and confidently so." This fusion of correctness and confidence into one quantity is why the $\{-1,+1\}$ labelling is worth it.

The trouble with the functional margin is that it is **not a real distance** — you can inflate it for free. Scale $\mathbf{w}$ and $b$ by 10 and every functional margin grows tenfold, yet the boundary $\mathbf{w}^\top\mathbf{x}+b=0$ and all its predictions are unchanged (the line $10\mathbf{w}^\top\mathbf{x}+10b=0$ is the same line). So the functional margin measures confidence only relative to the arbitrary length of $\mathbf{w}$.

The **geometric margin** removes that arbitrariness by dividing out the length of $\mathbf{w}$:

$$\gamma_i = \frac{y_i\,(\mathbf{w}^\top \mathbf{x}_i + b)}{\|\mathbf{w}\|}$$

where $\|\mathbf{w}\| = \sqrt{w_1^2 + \cdots + w_d^2}$ is the Euclidean length of the weight vector. *In words:* the geometric margin is the functional margin measured in true units of distance — it is the actual perpendicular distance, in the feature space, from the point to the hyperplane, signed so that it is positive when the point is on the correct side. Unlike its functional cousin, it does **not** change when you rescale $\mathbf{w}$ and $b$, because the numerator and the denominator scale together and cancel.

### Why $\|\mathbf{w}\|$ is the right thing to divide by

It is worth seeing *why* dividing by $\|\mathbf{w}\|$ converts the score into a genuine distance, rather than taking it on faith. Pick any point $\mathbf{x}$ and drop a perpendicular onto the hyperplane, landing at the foot $\mathbf{x}_\perp$. Because the perpendicular runs in the direction of the normal $\mathbf{w}$, we can write $\mathbf{x} = \mathbf{x}_\perp + r\,\frac{\mathbf{w}}{\|\mathbf{w}\|}$, where $r$ is the signed distance we are after (how many unit steps along $\mathbf{w}$ it takes to get from the boundary to the point). Now apply $\mathbf{w}^\top(\cdot) + b$ to both sides. The foot satisfies $\mathbf{w}^\top\mathbf{x}_\perp + b = 0$ because it lies *on* the boundary, so

$$\mathbf{w}^\top\mathbf{x} + b = \underbrace{(\mathbf{w}^\top\mathbf{x}_\perp + b)}_{0} + r\,\frac{\mathbf{w}^\top\mathbf{w}}{\|\mathbf{w}\|} = r\,\frac{\|\mathbf{w}\|^2}{\|\mathbf{w}\|} = r\,\|\mathbf{w}\|.$$

Solving, $r = (\mathbf{w}^\top\mathbf{x} + b)/\|\mathbf{w}\|$. *In words:* the signed score divided by $\|\mathbf{w}\|$ literally *is* the perpendicular distance from the point to the boundary — that is what the geometric margin computes, and the algebra above is the proof, not an analogy.

The **margin of the whole dataset** is then the smallest geometric margin over all training points — the clearance to the closest point on either side. The SVM's mission, stated precisely for the first time, is to choose $\mathbf{w}$ and $b$ to **maximize that smallest geometric margin.**

---

## 3. The Hard-Margin Optimization Problem

We now turn "maximize the smallest clearance" into an equation we can actually solve. This section is the conceptual heart; take it slowly.

We want to choose $\mathbf{w}, b$ to maximize the dataset margin $\gamma = \min_i \gamma_i$. Written directly that is an awkward max-min problem. The trick that tames it exploits the rescaling freedom we noticed above: since multiplying $(\mathbf{w}, b)$ by any positive constant changes neither the boundary nor the geometric margins, we are free to *fix the scale* however we like. We choose the scale so that the closest points have **functional** margin exactly 1:

$$\min_i \; y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) = 1.$$

*In words:* we calibrate the length of $\mathbf{w}$ so that the nearest training points sit exactly on the lines $\mathbf{w}^\top\mathbf{x}+b = \pm 1$. This is not an assumption about the data — it is a free choice of units, like deciding to measure in metres rather than feet.

With that calibration, the geometric margin of the closest point becomes $\gamma = \frac{1}{\|\mathbf{w}\|}$, and the full width of the corridor (from the $-1$ line to the $+1$ line) is $\frac{2}{\|\mathbf{w}\|}$. So **maximizing the margin is the same as maximizing $\frac{1}{\|\mathbf{w}\|}$, which is the same as minimizing $\|\mathbf{w}\|$, which is the same as minimizing $\frac12\|\mathbf{w}\|^2$.** (The square removes the square-root inside the norm and makes the function smooth; the $\frac12$ is cosmetic, to make a later derivative clean. Neither changes the location of the minimum.) Meanwhile the calibration, applied to every point and not just the closest, becomes the constraint that no point may intrude into the corridor. This gives the **hard-margin SVM**:

$$\boxed{\;\min_{\mathbf{w},\,b}\; \tfrac12 \|\mathbf{w}\|^2 \qquad \text{subject to}\qquad y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 \quad \text{for every } i.\;}$$

*In words:* find the shortest possible weight vector (equivalently, the widest corridor) such that every training point lands on the correct side of its margin line — positives at score $\ge +1$, negatives at score $\le -1$. "Hard" margin means the constraints are absolute: not a single point is allowed inside the corridor, which only makes sense when the data is perfectly separable. We relax this in Section 6.

This is a **quadratic program**: a quadratic objective ($\frac12\|\mathbf{w}\|^2$) with linear inequality constraints. Such problems are **convex** — bowl-shaped with no false local minima — so a solver is guaranteed to find the single global optimum. That convexity is a major selling point of SVMs: unlike a neural network, there is one right answer and you will find it.

### Why the constraint is "$\ge 1$" and not "$> 0$"

A natural question: to merely separate the classes we only need $y_i(\mathbf{w}^\top\mathbf{x}_i + b) > 0$ (correct side). Why demand $\ge 1$? Because $>0$ alone is satisfied by infinitely many boundaries, including terrible ones that graze the data, and — having no scale — it gives the optimizer nothing to push against. The $\ge 1$ does two jobs at once: the "$\ge$" keeps every point on the correct side of the corridor, and the "$1$" pins down the scale so that "make $\|\mathbf{w}\|$ small" actually *means* "make the corridor wide." Remove the 1 and you could shrink $\|\mathbf{w}\|$ to zero for free without widening anything. The constant 1 is what couples the objective to the geometry.

---

## 4. Algorithm Overview

Before the worked example, here is the shape of the whole method end to end. There are two equivalent ways to state the optimization — the **primal** (solve for $\mathbf{w}, b$ directly) and the **dual** (solve for one weight $\alpha_i$ per training point) — and the dual is what unlocks kernels, so both appear.

```
function TRAIN(data (x_i, y_i), penalty C, kernel K):
    # Solve the (convex) quadratic program. Conceptually, the DUAL form:
    #   maximize over alpha:  sum_i alpha_i
    #                         - 1/2 * sum_i sum_j alpha_i alpha_j y_i y_j K(x_i, x_j)
    #   subject to:           0 <= alpha_i <= C   (the box; C = infinity => hard margin)
    #                         sum_i alpha_i y_i = 0
    alpha = solve_quadratic_program(...)
    support_vectors = { i : alpha_i > 0 }          # the points that matter
    # Bias from any point on the margin (0 < alpha_i < C):
    b = average over such i of [ y_i - sum_j alpha_j y_j K(x_j, x_i) ]
    return alpha, support_vectors, b

function PREDICT(new point x):
    score = sum over support vectors j of [ alpha_j y_j K(x_j, x) ] + b
    return sign(score)
```

Read through this once to get the shape of it. Training solves a convex quadratic program and discovers which points are support vectors (the only ones with nonzero $\alpha_i$); prediction just adds up kernel similarities to those support vectors. The worked example below runs the *hard-margin* version by hand on a tiny dataset — then we return and explain every line: where the dual comes from, why $\alpha_i$ is zero for non-support-vectors, what $C$ does, and what $K$ is.

---

## 5. Worked Example: Four Corners and Two Outliers

We will solve a hard-margin SVM completely by hand on a dataset small enough that we can see every number, yet rich enough to show the signature behaviour — that most points turn out not to matter.

The six points are:

| Point | $x_1$ | $x_2$ | Label $y$ |
|-------|-------|-------|-----------|
| $A$   | 3     | 1     | $+1$      |
| $B$   | 3     | $-1$  | $+1$      |
| $C$   | 5     | 0     | $+1$      |
| $D$   | 1     | 1     | $-1$      |
| $E$   | 1     | $-1$  | $-1$      |
| $F$   | $-1$  | 0     | $-1$      |

The three positives ($A, B, C$) sit on the right, the three negatives ($D, E, F$) on the left, and by eye the obvious separator is the **vertical line $x_1 = 2$**, exactly halfway between the right-most negatives (at $x_1 = 1$) and the left-most positives (at $x_1 = 3$). Let us confirm that the maximum-margin machine agrees, and watch the support vectors emerge.

**Step 1 — Guess the geometry from symmetry.** Because the configuration is mirror-symmetric about the horizontal axis and the natural boundary is vertical, the weight vector (which is perpendicular to the boundary) must point purely horizontally: $\mathbf{w} = (w_1, 0)$. The boundary $x_1 = 2$ means the two margin lines should be the closest points on each side, at $x_1 = 3$ (positives $A, B$) and $x_1 = 1$ (negatives $D, E$). The far points $C = (5,0)$ and $F = (-1,0)$ are deep in their own territory and should not touch the corridor.

**Step 2 — Impose the calibration $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$ on the closest points.** For positive $A = (3, 1)$: $\;(+1)\big(w_1\cdot 3 + 0\cdot 1 + b\big) = 1 \Rightarrow 3w_1 + b = 1.$ For negative $D = (1, 1)$: $\;(-1)\big(w_1\cdot 1 + 0\cdot 1 + b\big) = 1 \Rightarrow -(w_1 + b) = 1 \Rightarrow w_1 + b = -1.$ Subtract the second equation from the first:

$$(3w_1 + b) - (w_1 + b) = 1 - (-1) \;\Rightarrow\; 2w_1 = 2 \;\Rightarrow\; w_1 = 1, \qquad b = -1 - w_1 = -2.$$

So $\mathbf{w} = (1, 0)$ and $b = -2$, giving the boundary $x_1 - 2 = 0$, i.e. $x_1 = 2$ — exactly as our eyes predicted.

**Step 3 — Read off the margin.** With $\|\mathbf{w}\| = \sqrt{1^2 + 0^2} = 1$, the geometric margin is $\gamma = \frac{1}{\|\mathbf{w}\|} = 1$ on each side, and the full corridor width is $\frac{2}{\|\mathbf{w}\|} = 2$. The corridor runs from $x_1 = 1$ to $x_1 = 3$.

**Step 4 — Check the non-closest points satisfy (but do not saturate) the constraints.** For $C = (5,0)$: $\;y(\mathbf{w}^\top\mathbf{x}+b) = (+1)(5 - 2) = 3 \ge 1$ ✓ — comfortably outside the corridor, constraint slack. For $F = (-1,0)$: $\;(-1)(-1 - 2) = 3 \ge 1$ ✓ — likewise. So $C$ and $F$ obey the rules with room to spare; their constraints are *inactive*. Points $A, B, D, E$ instead sit *exactly* on their margin lines (margin $= 1$): their constraints are *active*. **The active points are the support vectors.**

**Step 5 — Confirm via the dual (and meet the $\alpha$'s).** Section 6 derives the dual; here we just use it to double-check and to see the support vectors arithmetically. In the dual, each point gets a weight $\alpha_i \ge 0$, the recovered weight vector is $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$, and points strictly outside the corridor are forced to $\alpha_i = 0$. So set $\alpha_C = \alpha_F = 0$ and, by the up-down symmetry, let the two active positives share one value $\alpha_A = \alpha_B = \alpha$ and the two active negatives share $\alpha_D = \alpha_E = \alpha$ (the dual constraint $\sum_i \alpha_i y_i = 0$ forces the positive and negative totals to match, so they are equal). Then

$$\mathbf{w} = \alpha\big[(3,1) + (3,-1)\big] - \alpha\big[(1,1) + (1,-1)\big] = \alpha\big[(6,0) - (2,0)\big] = \alpha\,(4, 0).$$

We need $\mathbf{w} = (1, 0)$, so $4\alpha = 1 \Rightarrow \alpha = \tfrac14$. Every support vector carries $\alpha_i = 0.25$; the two interior points carry $\alpha_i = 0$.

**Step 6 — Recover $b$ from a support vector and sanity-check duality.** Using $b = y_k - \mathbf{w}^\top\mathbf{x}_k$ on support vector $A=(3,1)$: $\;b = 1 - (1\cdot 3 + 0\cdot 1) = -2$ ✓, matching Step 2. As a final consistency check, the primal objective is $\frac12\|\mathbf{w}\|^2 = \frac12(1) = 0.5$, while the dual objective $\sum_i \alpha_i - \frac12\|\mathbf{w}\|^2 = (4\times 0.25) - 0.5 = 1 - 0.5 = 0.5$. They are equal, as **strong duality** (Section 6) promises — a reassuring sign that we solved it correctly.

The figure below shows the finished machine. Notice the punchline that the whole chapter keeps returning to: of six points, only four — the ones touching the corridor edge — had any influence. Delete $C$ or $F$ entirely and the boundary does not move an inch. That is the defining trait of an SVM, and it is what makes it both compact and robust.

![The hard-margin SVM solution on the worked-example dataset. The solid line is the decision boundary $x_1=2$; the dashed lines are the margins at $x_1=1$ (score $-1$) and $x_1=3$ (score $+1$). The four points touching the margin (circled) are the support vectors with $\alpha_i=0.25$; the two interior points have $\alpha_i=0$ and could be deleted without changing the boundary. The corridor has width $2/\|\mathbf{w}\|=2$, and $\mathbf{w}=(1,0)$ points perpendicular to the boundary.](resources/images/07_margin_geometry.png)

---

## 6. The Mechanisms in Detail

You have watched the machine produce an answer. Now here is *why* each step is what it is — the parts the worked example used on faith.

### Why maximize the margin? The generalization argument

We asserted at the start that the widest corridor generalizes best. Here is the reasoning. A test point drawn from the same distribution as the training data will land near, but not exactly on, the training points. If the boundary skims close to the training data (a narrow margin), even a small perturbation can flip a point across it and cause a misclassification. A wide margin is a buffer: every point can wobble by up to the margin width and still be classified correctly. More formally, statistical learning theory shows that the capacity of a large-margin classifier to overfit is controlled not by the number of features $d$ but by the quantity $\frac{R^2}{\gamma^2}$, where $R$ is the radius of the smallest ball containing the data and $\gamma$ is the margin. *In words:* a bigger margin $\gamma$ provably shrinks the bound on test error, **independently of how many dimensions you are in**. This is the theoretical licence for the kernel trick to lift data into enormous (even infinite) dimensional spaces without the usual curse of dimensionality — the margin, not the dimension, governs generalization.

### From primal to dual: the method of Lagrange multipliers

The primal problem of Section 3 minimizes $\frac12\|\mathbf{w}\|^2$ subject to inequality constraints. The standard tool for optimizing under constraints is the **Lagrangian**, which folds each constraint into the objective with its own multiplier. We introduce one multiplier $\alpha_i \ge 0$ per training point — $\alpha_i$ is, in plain English, *the price the optimizer is willing to pay to violate the $i$-th constraint*, and it will turn out to measure how hard point $i$ pushes on the boundary. The Lagrangian is

$$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|^2 - \sum_{i=1}^{n} \alpha_i\big[\,y_i(\mathbf{w}^\top\mathbf{x}_i + b) - 1\,\big].$$

*In words:* start from the thing we want to minimize, and subtract, for each point, its multiplier times "how much the constraint is satisfied by." A point that exactly meets its constraint contributes nothing extra; a point with room to spare would *want* a negative contribution, which (as we will see) forces its multiplier to zero.

To find the optimum we set the derivatives of $\mathcal{L}$ with respect to the primal variables $\mathbf{w}$ and $b$ to zero. Differentiating with respect to $\mathbf{w}$:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = \mathbf{w} - \sum_i \alpha_i y_i \mathbf{x}_i = 0 \;\Longrightarrow\; \boxed{\;\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i\;}$$

*In words:* the optimal weight vector is a **weighted sum of the training points**, each weighted by its multiplier $\alpha_i$ and its label $y_i$. Points with $\alpha_i = 0$ drop out entirely — so $\mathbf{w}$ is built only from the support vectors. This is the equation we used in Step 5. Differentiating with respect to $b$:

$$\frac{\partial \mathcal{L}}{\partial b} = -\sum_i \alpha_i y_i = 0 \;\Longrightarrow\; \boxed{\;\sum_i \alpha_i y_i = 0\;}$$

*In words:* at the optimum the multipliers, signed by their labels, must balance — the total "pull" from the positive support vectors equals the total pull from the negatives. This is the constraint we invoked in Step 5 to argue the positive and negative $\alpha$'s share a common value.

Substituting these two results back into $\mathcal{L}$ (a few lines of algebra that cancel the $b$ term and collapse the $\frac12\|\mathbf{w}\|^2$ against the linear term) eliminates $\mathbf{w}$ and $b$ entirely and leaves a problem purely in the $\alpha$'s — the **dual problem**:

$$\max_{\boldsymbol{\alpha}}\; \sum_{i=1}^n \alpha_i - \frac12 \sum_{i=1}^n\sum_{j=1}^n \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j \qquad \text{s.t.}\quad \alpha_i \ge 0,\;\; \sum_i \alpha_i y_i = 0.$$

*In words:* find the per-point weights $\alpha_i$ that maximize "total weight, minus a penalty for putting large weight on pairs of same-side points that are similar (large dot product)." The first term wants every $\alpha_i$ big; the second term punishes redundancy, so the optimizer spreads weight only onto the few points that genuinely pin the boundary.

### The single most important observation: only dot products appear

Stare at the dual objective. The training data enters **only** through the dot products $\mathbf{x}_i^\top\mathbf{x}_j$ — the raw coordinates never appear alone, only in pairwise inner products. Likewise the prediction rule, after substituting $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$, becomes

$$f(\mathbf{x}) = \operatorname{sign}\!\Big(\sum_i \alpha_i y_i\, \mathbf{x}_i^\top \mathbf{x} + b\Big),$$

which again touches the data only through dot products $\mathbf{x}_i^\top\mathbf{x}$. This is not a minor curiosity — it is the hinge on which the entire kernel trick swings (Section 7). If we can compute dot products in some richer space without visiting that space, we get a non-linear SVM for free.

### Support vectors and the KKT conditions

Why exactly is $\alpha_i = 0$ for the interior points? The answer is a set of optimality conditions for constrained problems called the **Karush–Kuhn–Tucker (KKT) conditions**, of which the crucial one here is **complementary slackness**:

$$\alpha_i\,\big[\,y_i(\mathbf{w}^\top\mathbf{x}_i + b) - 1\,\big] = 0 \quad\text{for every } i.$$

*In words:* for each point, *either* its multiplier $\alpha_i$ is zero *or* its constraint is met with equality (the bracket is zero) — at least one of the two must hold, never both nonzero. Read off the two cases. If a point sits strictly outside the corridor, then $y_i(\mathbf{w}^\top\mathbf{x}_i+b) > 1$, the bracket is nonzero, so $\alpha_i$ must be **zero** — the point exerts no force and is not a support vector (this is $C$ and $F$). If a point sits exactly on the margin line, the bracket is zero, so $\alpha_i$ is **allowed** to be positive — the point can push on the boundary and *is* a support vector (this is $A, B, D, E$). This is the precise mechanism behind "only the borderline points matter," and it is why an SVM model is compact: it stores only the support vectors.

### Recovering the bias $b$

The dual solves for the $\alpha$'s and hence for $\mathbf{w}$, but $b$ dropped out of the dual (its derivative gave a constraint, not a value). We recover it from any support vector $k$ lying exactly on the margin, where $y_k(\mathbf{w}^\top\mathbf{x}_k + b) = 1$ holds with equality. Solving for $b$ and multiplying through by $y_k$ (using $y_k^2 = 1$):

$$b = y_k - \mathbf{w}^\top\mathbf{x}_k = y_k - \sum_j \alpha_j y_j\,\mathbf{x}_j^\top\mathbf{x}_k.$$

*In words:* the bias is whatever value makes a known margin point score exactly its label. In practice one averages this over all margin support vectors for numerical stability — but in our clean worked example any single one gave $b = -2$ exactly.

### The soft margin: when the data overlaps

Everything so far assumed the classes can be perfectly separated by a hyperplane. Real data almost never can — there is noise, mislabelling, and genuine class overlap. A hard margin in that situation has *no feasible solution at all*: there is simply no line with every point on the correct side, so the optimizer fails. Worse, even when separation is technically possible, a single freak outlier can drag the maximum-margin boundary into a terrible position just to keep that one point out of the corridor.

The fix, due to Cortes and Vapnik (1995), is to let points violate the margin for a price. We introduce one **slack variable** $\xi_i \ge 0$ per point ($\xi_i$, read "ksi", measures how far point $i$ intrudes past its margin line, in functional-margin units) and relax the constraint to $y_i(\mathbf{w}^\top\mathbf{x}_i + b) \ge 1 - \xi_i$. A point with $\xi_i = 0$ is outside the corridor as before; $0 < \xi_i \le 1$ means it is inside the corridor but still correctly classified; $\xi_i > 1$ means it is on the wrong side of the boundary outright. We then pay for the total slack in the objective:

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}}\; \tfrac12\|\mathbf{w}\|^2 + C\sum_{i=1}^n \xi_i \qquad \text{s.t.}\quad y_i(\mathbf{w}^\top\mathbf{x}_i + b) \ge 1 - \xi_i,\;\; \xi_i \ge 0.$$

*In words:* widen the corridor (small $\|\mathbf{w}\|$) **and** keep total violation small, trading the two off through a knob $C$. The **penalty parameter** $C > 0$ sets the exchange rate: it is how many units of margin-width you are willing to give up to avoid one unit of slack. Large $C$ says "violations are expensive" and pushes toward the hard margin (few or no points allowed inside, low bias, high variance, risk of overfitting); small $C$ says "violations are cheap" and tolerates many points inside the corridor in exchange for a wider, smoother, more robust boundary (high bias, low variance). $C$ is the single most important hyperparameter of an SVM, and you tune it by cross-validation.

The beautiful part: working through the Lagrangian again, the slack variables and their multipliers cancel out, and the dual is **identical** to the hard-margin dual except that each $\alpha_i$ now has an upper bound:

$$\max_{\boldsymbol{\alpha}}\; \sum_i \alpha_i - \frac12\sum_{i,j}\alpha_i\alpha_j y_i y_j\,\mathbf{x}_i^\top\mathbf{x}_j \qquad \text{s.t.}\quad 0 \le \alpha_i \le C,\;\; \sum_i \alpha_i y_i = 0.$$

The only change from hard to soft margin is the box constraint $\alpha_i \le C$ (hard margin is the limit $C \to \infty$). This is the "box" in the pseudocode of Section 4. Now there are three kinds of point: $\alpha_i = 0$ (outside corridor, ignored), $0 < \alpha_i < C$ (exactly on margin, a "free" support vector used to compute $b$), and $\alpha_i = C$ (inside the corridor or misclassified, a "bound" support vector).

### The hinge-loss view: an SVM is regularized empirical risk

There is a second, illuminating way to read the soft-margin objective that connects SVMs to the rest of machine learning. Solve the constraint for the cheapest feasible slack: since we want $\xi_i$ as small as possible and need $\xi_i \ge 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)$ and $\xi_i \ge 0$, the optimal choice is $\xi_i = \max\!\big(0,\; 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$. Substituting that back turns the whole constrained program into an unconstrained one:

$$\min_{\mathbf{w}, b}\; \underbrace{\sum_{i=1}^n \max\!\big(0,\, 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)}_{\text{hinge loss (data fit)}} \;+\; \underbrace{\frac{1}{2C}\|\mathbf{w}\|^2}_{\text{regularization}}.$$

*In words:* an SVM minimizes the **hinge loss** plus an L2 penalty on the weights. The hinge loss $\max(0, 1 - \hat\gamma_i)$ charges nothing once a point is correctly classified beyond its margin (functional margin $\ge 1$), and charges linearly as the point falls short — it is "be right, with a margin of 1, or pay in proportion to how far you fall short." This is exactly the structure of regularized logistic regression, with the hinge loss swapped in for the log-loss. The difference is telling: log-loss is positive everywhere (every point, even a confident correct one, nudges the boundary), whereas the hinge is *flat zero* for comfortably-correct points — which is precisely why those points get $\alpha_i = 0$ and why SVM solutions are sparse in support vectors while logistic regression uses every point.

---

## 7. The Kernel Trick: Non-Linear Boundaries for Free

So far the boundary is a flat hyperplane. Most interesting data is not linearly separable — think of one class forming a ring around the other. The classic move is to **engineer new features**: add $x_1^2$, $x_2^2$, $x_1 x_2$, and so on, until the classes become separable in the enlarged space, where a flat hyperplane corresponds to a curved boundary back in the original space. The problem is cost: for degree-$p$ polynomials of $d$ features there are on the order of $d^p$ new features, which explodes — degree 2 on a 1000-pixel image already means half a million features to compute and store. The kernel trick makes this explosion vanish.

Recall the pivotal observation from Section 6: the SVM touches the data **only through dot products** $\mathbf{x}_i^\top\mathbf{x}_j$. Suppose we map each point through a feature map $\phi(\mathbf{x})$ into the enlarged space and run the SVM there; then the dot products become $\phi(\mathbf{x}_i)^\top\phi(\mathbf{x}_j)$. A **kernel function** $K$ is any function that computes that inner product directly from the original points, without ever building $\phi$:

$$K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)^\top \phi(\mathbf{x}_j).$$

*In words:* a kernel is a shortcut that returns "how similar these two points are in the rich feature space" using only their original coordinates, skipping the expensive trip into that space. Wherever the SVM math has $\mathbf{x}_i^\top\mathbf{x}_j$, we substitute $K(\mathbf{x}_i, \mathbf{x}_j)$, and instantly we are fitting a maximum-margin boundary in the rich space — but paying only the cost of the original space. That substitution is the entire trick.

### A concrete kernel where you can see the map

Take the **quadratic kernel** $K(\mathbf{u}, \mathbf{v}) = (\mathbf{u}^\top\mathbf{v})^2$ in two dimensions and expand it:

$$
(\mathbf{u}^\top\mathbf{v})^2 = (u_1 v_1 + u_2 v_2)^2 = u_1^2 v_1^2 + 2 u_1 u_2 v_1 v_2 + u_2^2 v_2^2
= \underbrace{(u_1^2,\, \sqrt{2}\,u_1 u_2,\, u_2^2)}_{\phi(\mathbf{u})}\cdot \underbrace{(v_1^2,\, \sqrt{2}\,v_1 v_2,\, v_2^2)}_{\phi(\mathbf{v})}.
$$

*In words:* squaring the ordinary dot product is **identical** to first mapping each point to the three quadratic features $(x_1^2, \sqrt2\,x_1 x_2, x_2^2)$ and then taking the dot product there — but the left-hand side never constructs those features; it just multiplies two numbers and squares the result. This is the trick in miniature: the same answer as the explicit feature map, at a fraction of the cost. For a high-degree polynomial in thousands of features the saving is the difference between feasible and impossible.

The figure makes the geometry vivid for the ring-shaped data that defeats any straight line. Lifting each point with the feature map $\phi(\mathbf{x}) = (x_1, x_2,\, x_1^2 + x_2^2)$ — adding a third coordinate equal to the squared distance from the origin — raises the outer ring higher than the inner one, and a flat horizontal plane in that 3-D space slices cleanly between them. Projected back down to 2-D, that plane is a *circle*: the non-linear boundary the SVM draws.

![Left: two concentric rings in the original input space, which no straight line can separate. Right: lifting each point to a third coordinate $x_1^2+x_2^2$ (its squared distance from the origin) raises the outer ring above the inner one, so a flat plane now separates the classes. Projected back to 2-D, that plane becomes a circular decision boundary. The kernel computes inner products in this lifted space without ever constructing the third coordinate.](resources/images/07_kernel_lift.png)

### The common kernels and when to use each

The **linear kernel** $K(\mathbf{u},\mathbf{v}) = \mathbf{u}^\top\mathbf{v}$ is just the plain SVM with no lifting; use it when the data is already high-dimensional and roughly linearly separable, above all in text classification, where it is fast and hard to beat.

The **polynomial kernel** $K(\mathbf{u},\mathbf{v}) = (\gamma\,\mathbf{u}^\top\mathbf{v} + r)^p$ maps to all feature interactions up to degree $p$; the parameters are the degree $p$, a scale $\gamma$, and an offset $r$. It is useful when you believe interactions of a known order matter, but high degrees are numerically touchy and it is used less often than the next one.

The **radial basis function (RBF) / Gaussian kernel** is the default workhorse:

$$K(\mathbf{u},\mathbf{v}) = \exp\!\big(-\gamma\,\|\mathbf{u} - \mathbf{v}\|^2\big).$$

*In words:* similarity falls off smoothly with distance — two points close together score near 1, far-apart points score near 0 — like a bump centred on each point. Its single parameter $\gamma > 0$ controls the bump width: **large $\gamma$** makes each point's influence local and the boundary wiggly (low bias, high variance — overfitting in the limit, where every point becomes its own island), while **small $\gamma$** makes influence broad and the boundary smooth (high bias, underfitting in the limit, where the boundary flattens toward linear). Remarkably, the RBF kernel corresponds to an *infinite-dimensional* feature map (its Taylor expansion has terms of every polynomial degree), so a flat hyperplane there can realize boundaries of essentially unlimited complexity — yet the margin, not the infinite dimension, keeps overfitting in check (Section 6's generalization argument). With the RBF kernel you tune the pair $(C, \gamma)$ jointly by grid-searched cross-validation; almost all of an SVM practitioner's tuning effort goes here.

### Which functions are valid kernels? Mercer's condition

Not every "similarity function" you invent is a legitimate kernel — it must genuinely equal an inner product in *some* feature space, otherwise the convex optimization breaks. **Mercer's theorem** gives the test: $K$ is a valid kernel if and only if, for every finite set of points, the matrix of pairwise kernel values $K_{ij} = K(\mathbf{x}_i, \mathbf{x}_j)$ is **symmetric positive semi-definite** (symmetric, with no negative eigenvalues). *In words:* the kernel must produce a similarity matrix that behaves like a genuine Gram matrix of inner products. The linear, polynomial, and RBF kernels all pass; this is also why you can build new kernels by adding or multiplying valid ones, since those operations preserve positive semi-definiteness.

---

## 8. Multiclass SVMs

An SVM is intrinsically a **two-class** machine — the whole story is one corridor between two groups. For $k > 2$ classes we stitch together several binary SVMs. **One-vs-Rest (OvR)** trains $k$ classifiers, each separating one class from all the others combined, and at prediction time picks the class whose SVM reports the most confident positive score; it needs only $k$ models but the sub-problems are imbalanced (one class versus everything). **One-vs-One (OvO)** trains a separate SVM for every *pair* of classes — $\binom{k}{2} = \frac{k(k-1)}{2}$ of them — and predicts by majority vote across all the duels; each sub-problem is small and balanced, but there are quadratically many. Scikit-learn's `SVC` uses OvO by default precisely because each pairwise problem trains on only the two classes' data, keeping the individual quadratic programs small even though there are more of them.

---

## 9. Edge Cases, Failure Modes, and Comparisons

Knowing when an SVM struggles is the difference between using it well and being burned.

The most common practical pitfall is **forgetting to scale the features**. Because the margin is measured by Euclidean distance, a feature ranging over $[0, 100000]$ utterly dominates one ranging over $[0, 1]$ — the boundary effectively ignores the small-range feature. SVMs are *not* scale-invariant the way decision trees are, so you must standardize (zero mean, unit variance) every feature before training. This single step is the most frequent fix for an SVM that "doesn't work."

A second issue is **scaling to large datasets**. Solving the quadratic program costs somewhere between $O(n^2)$ and $O(n^3)$ in the number of training points $n$, because the kernel matrix alone is $n \times n$. Beyond roughly 100,000 examples a kernel SVM becomes painfully slow, which is why on large data people either use a **linear** SVM (solvable in roughly $O(n)$ by specialized solvers like LIBLINEAR) or abandon SVMs for tree ensembles and neural networks. SVMs occupy a sweet spot of small-to-medium, dense, moderate-dimensional data.

A third is **no native probabilities**. An SVM outputs a signed distance, not a probability. Libraries bolt on probabilities by fitting a logistic curve to the scores (**Platt scaling**), but this requires extra internal cross-validation, is slow, and can be poorly calibrated — if you fundamentally need probabilities, logistic regression or a calibrated tree ensemble is a more honest choice.

The defining comparison is again with **logistic regression**, since both are regularized linear classifiers (Section 6's hinge-loss view). They differ in three ways that guide the choice. *Loss:* the hinge loss ignores points already correct-with-margin, so the SVM boundary is set by the hard cases near the frontier, whereas logistic regression's log-loss lets every point vote and yields probabilities. *Robustness:* because faraway points get zero weight, an SVM is less swayed by points deep in their own class than logistic regression is. *Non-linearity:* the kernel trick gives SVMs flexible curved boundaries with one hyperparameter, while logistic regression needs you to hand-build non-linear features. The rule of thumb: reach for an SVM when you have a clean, modest-sized dataset and want the most accurate boundary with little feature engineering; reach for logistic regression when you need calibrated probabilities, interpretable coefficients, or speed on very large data.

Against the **tree-based methods** of the previous chapters, the trade is smoothness versus structure. SVMs give a single smooth boundary and excel on continuous, dense data, but they handle categorical features and missing values poorly (everything must become a scaled number) and do not natively model feature interactions the way a tree's splits do. Gradient-boosted trees usually win on tabular data with mixed types; kernel SVMs win on smooth, continuous, medium-sized problems like many bioinformatics and image-descriptor tasks.

---

## 10. Industry Applications

**Text and document classification** was the SVM's breakout application in the late 1990s and 2000s. Bag-of-words vectors are extremely high-dimensional and sparse — exactly the regime where the margin, not the dimension, controls generalization — so a *linear* SVM classifies spam, routes support tickets, and tags topics at high accuracy and high speed. For two decades a linear SVM over TF-IDF features was the production-grade text classifier to beat, and it remains a strong, cheap baseline.

**Bioinformatics** leans on kernel SVMs heavily because the datasets are wide (tens of thousands of genes) but shallow (few patients) — the small-sample, high-dimension regime SVMs were built for. They classify tumour types from gene-expression microarrays, predict protein function and fold, and identify splice sites, often with custom **string kernels** that compare biological sequences directly.

**Image and handwriting recognition** used SVMs with RBF or polynomial kernels as the state of the art before deep learning — the famous MNIST digit benchmark was long led by SVMs, and they still appear as the classification head on top of learned feature extractors in resource-constrained or small-data vision systems.

**Finance and fault detection** use one-class and standard SVMs for **anomaly detection** — credit-card fraud, network intrusion, machine-failure prediction — where the clean geometric boundary and the ability to work from relatively few labelled anomalies are valuable.

Across all of these, the recurring reason to choose an SVM is the same: strong accuracy on small-to-medium datasets with little tuning beyond $C$ and $\gamma$, a convex problem with a guaranteed global optimum, and graceful behaviour in high dimensions.

---

## 11. Practical Implementation: scikit-learn on Breast Cancer

We use the **Breast Cancer Wisconsin** dataset built into scikit-learn — 569 tumours described by 30 continuous features (cell-nucleus measurements), labelled benign or malignant. It is the ideal SVM target: continuous features, moderate size, two classes, and a smooth boundary. The example deliberately demonstrates the one step beginners forget — feature scaling — with a clean A/B test: run the *identical* SVM (same $C$, same $\gamma$) on raw versus standardized features, so the only thing that changes is the scaling.

### Code

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# (1) RBF SVM on the RAW features, fixed C and gamma.
raw = SVC(kernel='rbf', C=1.0, gamma=0.1).fit(X_train, y_train)
print(f"Unscaled accuracy  (C=1, gamma=0.1) : {accuracy_score(y_test, raw.predict(X_test))*100:.2f}%")

# (2) The SAME hyperparameters, but standardize first — only scaling changes.
scaled = make_pipeline(StandardScaler(),
                       SVC(kernel='rbf', C=1.0, gamma=0.1)).fit(X_train, y_train)
print(f"Scaled accuracy    (C=1, gamma=0.1) : {accuracy_score(y_test, scaled.predict(X_test))*100:.2f}%")

# (3) Standardize AND tune C and gamma by 5-fold cross-validation.
pipe = make_pipeline(StandardScaler(), SVC(kernel='rbf'))
grid = GridSearchCV(
    pipe,
    {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': [1e-3, 1e-2, 1e-1, 'scale']},
    cv=5, n_jobs=-1)
grid.fit(X_train, y_train)

best = grid.best_estimator_
y_pred = best.predict(X_test)
print(f"Best params                         : {grid.best_params_}")
print(f"Scaled + tuned accuracy             : {accuracy_score(y_test, y_pred)*100:.2f}%")
n_sv = best.named_steps['svc'].n_support_
print(f"Support vectors                     : {n_sv.sum()} of {len(X_train)} training points "
      f"({n_sv.sum()/len(X_train)*100:.0f}%)\n")
print(classification_report(y_test, y_pred, target_names=['malignant', 'benign']))
```

### Output

```
Unscaled accuracy  (C=1, gamma=0.1) : 62.94%
Scaled accuracy    (C=1, gamma=0.1) : 97.20%
Best params                         : {'svc__C': 10, 'svc__gamma': 0.001}
Scaled + tuned accuracy             : 97.90%
Support vectors                     : 78 of 426 training points (18%)

              precision    recall  f1-score   support

   malignant       0.98      0.96      0.97        53
      benign       0.98      0.99      0.98        90

    accuracy                           0.98       143
   macro avg       0.98      0.98      0.98       143
weighted avg       0.98      0.98      0.98       143
```

### Reading the Code

**Steps (1) and (2) are a controlled experiment.** They run `SVC(kernel='rbf', C=1.0, gamma=0.1)` with *identical* hyperparameters; the only difference is that step (2) wraps a `StandardScaler` in front. Any change in accuracy is therefore attributable to scaling alone, with nothing else confounding it.

**`StandardScaler` inside a `make_pipeline`** also matters for *correctness*, not just convenience. Wrapping the scaler and the SVM in one pipeline guarantees the scaler is fit on the *training* fold only and then applied to the validation/test data — doing it by hand on the whole dataset would leak test statistics into training. The pipeline makes correct scaling automatic at every cross-validation split in step (3).

**`GridSearchCV` over `C` and `gamma`** performs the joint cross-validated search that Section 7 said is mandatory for an RBF SVM: for each $(C, \gamma)$ pair it runs 5-fold CV and keeps the best. The `svc__` prefix addresses the SVM step *inside* the pipeline. (The candidate value `'scale'` sets the width to $1/(d \cdot \operatorname{Var}(X))$, a data-dependent default worth including in the grid.)

**`n_support_`** reports how many training points became support vectors — the model's true size, since prediction cost scales with this number, not the full training set.

### Reading the Results

**The headline is the jump from 62.94% to 97.20% caused by scaling alone** — same kernel, same $C=1$, same $\gamma=0.1$, a 34-point swing from nothing but standardizing the inputs. And 62.94% is not merely mediocre: it is *exactly* the majority-class baseline (357 of 569 tumours are benign $\approx 62.7\%$), meaning the unscaled model has collapsed to predicting "benign" for almost everything. The reason is geometric: with raw features, "area" ranges into the thousands while "smoothness" hovers around 0.1, so the Euclidean distance inside the RBF kernel is dictated entirely by the few large-range features and the rest are invisible. Standardizing puts all 30 features on equal footing and the boundary can finally use them. This is the single most important practical habit with SVMs, and holding the hyperparameters fixed makes the cause unambiguous.

**Tuning then adds a final half-point, from 97.20% to 97.90%**, choosing $C=10$ and a small $\gamma=0.001$ (a smooth, broad-kernel boundary) — a reminder that once the data is scaled, sensible defaults were already close and the search mostly confirms rather than rescues.

**Only 18% of the training points are support vectors.** The benign/malignant boundary is decided by 78 borderline cases; the other 348 points sit comfortably in their own region with $\alpha_i = 0$ and could be deleted without changing the model — the sparsity the KKT conditions promised in Section 6, now visible on real data. With balanced 0.98 precision and recall, this is the SVM on its home turf: a clean, continuous, moderate-dimensional dataset where a properly scaled, lightly tuned maximum-margin boundary is hard to beat.

---

## 12. Connections and What Comes Next

The SVM ties together threads from across this course. Its hinge-loss-plus-L2 form (Section 6) reveals it as a sibling of **regularized logistic regression**, differing only in the loss — making the choice between them a concrete question about whether you need probabilities or a margin. Its reliance on the **dual** and on dot products is your first encounter with kernel methods, a whole family (kernel ridge regression, kernel PCA, Gaussian processes) built on the same "compute inner products in a rich space cheaply" idea. And the maximum-margin principle reappears, softened and stochastic, in the implicit regularization of modern neural networks.

There are two natural directions to go deeper.

**Optional rabbit hole — Sequential Minimal Optimization (SMO).** We solved the dual by hand on six points, but how does a solver handle a million? The dual is a quadratic program with one variable per point and an $n \times n$ kernel matrix that may not even fit in memory. **SMO** (Platt, 1998), the algorithm inside LIBSVM, sidesteps this by optimizing just *two* $\alpha$'s at a time — the smallest update the equality constraint $\sum_i\alpha_i y_i = 0$ permits — which has a closed-form solution, and iterating to convergence. It never materializes the full matrix and is what makes kernel SVMs practical at all. If you wondered what `solve_quadratic_program` actually does, this is it.

**Optional rabbit hole — Support Vector Regression (SVR).** The same machinery solves *regression*, not just classification, by flipping the margin idea inside out. Instead of a corridor that must be *empty*, SVR fits a tube of width $\varepsilon$ that the regression line tries to keep all points *inside*, paying a penalty only for points that fall outside the tube (an "$\varepsilon$-insensitive" loss). The result inherits everything good about SVMs — kernels for non-linear curves, sparsity in support vectors, a convex problem — for predicting continuous targets. If you liked how the margin gave classification a robustness guarantee, SVR is that same idea aimed at curve-fitting.

---

## Summary

A Support Vector Machine separates two classes with the **widest possible corridor**, betting that the maximum-margin boundary generalizes best — a bet that statistical learning theory backs, since test error is controlled by the margin rather than the number of dimensions. We made "widest corridor" precise by distinguishing the scale-dependent **functional margin** from the true-distance **geometric margin**, then fixed the scale so the closest points sit at functional margin 1, which turned margin-maximization into the clean convex program **minimize $\frac12\|\mathbf{w}\|^2$ subject to $y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1$**.

We solved that program completely by hand on a six-point dataset, recovering $\mathbf{w}=(1,0)$, $b=-2$, a margin of width 2, and the signature result that **only the four borderline points were support vectors** while the two interior points were irrelevant. The **Lagrangian dual** explained why: it rewrites the problem in per-point weights $\alpha_i$, the **KKT complementary-slackness** condition forces $\alpha_i=0$ for every point outside the corridor, and the recovered weight $\mathbf{w}=\sum_i\alpha_i y_i\mathbf{x}_i$ is built from support vectors alone. The **soft margin** (penalty $C$, slack $\xi_i$) relaxes the corridor so overlapping real data becomes solvable and outliers stop hijacking the boundary, and its **hinge-loss** form exposes the SVM as regularized empirical risk minimization, a sibling of logistic regression that ignores comfortably-correct points.

Because the math touches the data **only through dot products**, the **kernel trick** substitutes $K(\mathbf{x}_i,\mathbf{x}_j)$ for $\mathbf{x}_i^\top\mathbf{x}_j$ and fits non-linear boundaries — circular, polynomial, or arbitrarily complex (the RBF kernel, the default, corresponds to an infinite-dimensional space) — at the cost of the original dimension, never constructing the lifted features. We saw the trade-offs (mandatory feature scaling, $O(n^2)$–$O(n^3)$ training, no native probabilities, two-class by nature) and the comparisons that place SVMs in the small-to-medium, dense, continuous sweet spot. On the Breast Cancer dataset the practical payoff and the central caution arrived together: with hyperparameters held fixed, the same RBF SVM scored **62.9% on raw features and 97.2% on scaled ones** (tuning then nudged it to 97.9%), using only 18% of the data as support vectors — geometry, robustness, and the importance of standardization, all in one experiment.
