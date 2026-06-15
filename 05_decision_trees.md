# Decision Trees

**Interactive visualization:** [05_decision_trees_interactive.html](05_decision_trees_interactive.html)

---

## 1. The Problem and Core Intuition

Imagine you are a doctor trying to diagnose whether a patient has a disease. You don't compute a weighted sum of symptoms — you ask a series of questions: *"Does the patient have a fever? If yes, is it above 39°C? If yes, do they have a rash?"* Each answer narrows the possibilities until you reach a diagnosis. A **decision tree** is exactly this: a flowchart of questions about the input features, where each path from root to leaf corresponds to a conjunction of conditions and ends in a prediction.

**But why do we need this when we already have logistic regression, k-NN, and Naive Bayes?** The answer is in what each of those models silently assumes.

*Logistic regression* draws a single straight-line boundary between classes (a hyperplane in higher dimensions). For it to capture a rule like "if Outlook=Sunny AND Humidity=High then No," you would need to manually engineer the interaction feature Outlook_Sunny × Humidity_High — and you have to know ahead of time that this particular interaction matters. For 10 features, there are 45 possible pairwise interactions and 120 three-way interactions; manually searching for the right ones is not scalable.

*k-Nearest Neighbors* adapts to any boundary shape but produces no model you can inspect. There is nothing to print, audit, or explain — just a lookup into the training set. When a loan officer needs to tell an applicant *why* they were denied, k-NN gives no answer.

*Naive Bayes* handles interactions even worse: it assumes all features are conditionally independent given the class. The moment "Outlook=Sunny AND Humidity=High" means something different than either feature alone, Naive Bayes's core assumption breaks.

Decision trees side-step all three problems. They discover interactions between features automatically during training — every additional level of depth captures a deeper conjunction of conditions. They handle categorical and numeric features together without normalization. And they produce a model a non-expert can read line by line and challenge. This last property — interpretability — is not just aesthetically convenient. In healthcare, banking, and insurance, models must often be explainable to regulators and affected individuals by law (EU GDPR Article 22, US Fair Lending laws). A decision tree is one of the few models that is simultaneously powerful and natively transparent.

More precisely, a decision tree partitions the input feature space into non-overlapping rectangular regions and assigns each region a constant output — a class label for classification, or a numerical value for regression. The "tree" metaphor comes from how this partition is built recursively: start with the full dataset, ask which feature best separates the classes, split into subsets, and repeat within each subset until the subsets are pure (or small enough to stop).

**What do they solve?** Both supervised classification (predict a category) and regression (predict a number). The same algorithmic skeleton applies to both; only the splitting criterion changes.

---

## 2. Background: Information Theory

Before you can understand how a decision tree *chooses* which feature to split on, you need one idea from information theory: **entropy**.

### Entropy

Entropy measures **uncertainty** (or equivalently, impurity) in a set of labels. Given a dataset $S$ with $K$ classes where class $k$ has proportion $p_k$:

$$H(S) = -\sum_{k=1}^{K} p_k \log_2 p_k$$

*In words:* sum over all classes the probability of that class times the log (base 2) of that probability, then negate.

Entropy is 0 when the set is perfectly pure — all examples belong to one class, so there is no uncertainty. Entropy is maximized at 1.0 (for binary) when the classes are exactly balanced, because that is when you know the least about what to expect. For a binary problem with $p$ positive examples:

$$H = -p \log_2 p - (1-p)\log_2(1-p)$$

This curve starts at 0 (when $p=0$ or $p=1$) and peaks at 1.0 when $p=0.5$.

### Why not just use error rate?

A natural alternative to entropy is the classification error $1 - \max_k p_k$, which is always a valid impurity measure. The reason decision tree algorithms prefer entropy (or Gini impurity, discussed later) is that error rate is **not sensitive to how the minority class is distributed across splits**. Consider two candidate splits that both have 50% error on the root node:

- **Split A:** Left child has 0% error, right child has 100% error.
- **Split B:** Both children have 50% error.

The error rate says these are equally good — it cannot tell them apart! Entropy correctly identifies Split A as far better, because one pure child (H=0) is worth a great deal. Entropy is also a concave function, which gives it nice mathematical properties when aggregating across splits.

### Why log base 2?

The log base 2 gives entropy units of **bits** — the number of binary questions you would need to ask on average to identify a randomly drawn label. This connection to coding theory (Shannon, 1948) is not just aesthetic: the entropy of a distribution is the theoretical minimum number of bits needed to encode samples from it. In practice for ML you can use any logarithm base; it only changes the scale, not which split is chosen.

### A subtle detail: what is $0 \log_2 0$?

When a class has probability 0, the term $0 \log_2 0$ appears. Mathematically this is the limit $\lim_{p \to 0} p \log_2 p = 0$, which makes sense: a class that never appears contributes no uncertainty. All tree algorithms treat $0 \log_2 0 = 0$ by convention.

### Information Gain

Once you have entropy, the natural question is: *by how much does a particular split reduce uncertainty?* This is **Information Gain**:

$$\text{IG}(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} \cdot H(S_v)$$

where $S_v$ is the subset of $S$ where feature $A$ has value $v$. The sum on the right is the **weighted entropy** after the split — a weighted average of child entropies, weighted by child size. Information Gain is how much entropy you *lose* (i.e., how much uncertainty you *remove*) by knowing the value of feature $A$.

### Gini Impurity

The ID3 and C4.5 algorithms use entropy and information gain. CART uses a different impurity measure called **Gini impurity**:

$$G(S) = 1 - \sum_{k=1}^{K} p_k^2$$

*In words:* one minus the sum of squared class probabilities. Gini impurity measures the probability that a randomly chosen example would be misclassified if it were labeled according to the class distribution of the node. Like entropy, it is 0 for a pure node and maximized when classes are balanced (0.5 for binary).

Gini is faster to compute than entropy (no logarithms), and in practice produces nearly identical trees. The difference only shows up at the margins, and neither is universally better.

---

## 3. The ID3 Algorithm

**ID3** (Iterative Dichotomiser 3) was introduced by Ross Quinlan in 1986 and is the ancestor of all practical decision tree algorithms. It handles classification with categorical features only.

### The Algorithm

Here is the full algorithm first, then a line-by-line walkthrough:

```
function ID3(S, Features, TargetAttribute):
    if all examples in S have the same label:
        return leaf node with that label
    if Features is empty:
        return leaf node with the majority label in S

    A* = argmax over A in Features of IG(S, A)

    Create a decision node on feature A*
    for each value v of A*:
        S_v = subset of S where A* = v
        if S_v is empty:
            add leaf with majority label of S
        else:
            add subtree = ID3(S_v, Features \ {A*}, TargetAttribute)

    return the decision node
```

The function is called recursively. Each call receives three things: **S** (the current set of training examples at this node), **Features** (the features still available to split on — this list shrinks as the tree grows), and **TargetAttribute** (the column we're predicting, unchanged throughout).


**Stopping condition 1 — pure node:**

```
if all examples in S have the same label:
    return leaf node with that label
```

This is the clean exit. If every example in the current subset already belongs to the same class, there's nothing left to split — the node is pure and we attach a leaf. In the Play Tennis example, all four Overcast examples are "Yes", so the Overcast branch immediately returns a Yes leaf without examining any more features.


**Stopping condition 2 — ran out of features:**

```
if Features is empty:
    return leaf node with the majority label in S
```

This is the non-obvious exit. It fires when you've used *every available feature* to split on, yet the remaining examples are still a mix of classes. How can this happen?

Consider two training examples with *identical values for every feature* but *different labels* — for example, the same weather conditions recorded on two different days, one where you played tennis and one where you didn't. No matter how many splits you make, you will never separate them. Eventually all features are exhausted and you're stuck with a mixed node.

The only thing ID3 can do is predict the majority class of whatever examples are left here. This is a forced bet: if 3 are "Yes" and 2 are "No", predict "Yes". This case never arises in a clean noise-free dataset, but it happens regularly with real data, and it's where overfitting begins — the tree has "explained" as much as the features allow.


**Choosing the best feature:**

```
A* = argmax over A in Features of IG(S, A)
```

Compute the information gain of every remaining feature on the current subset S, and pick the winner. This is the central greedy choice. The word "greedy" here is important: the algorithm picks what looks best *right now* with no look-ahead. It does not consider whether choosing this feature today will lead to better or worse splits two levels down. Finding the globally optimal tree (minimum depth, correct on all training examples) is NP-hard, so greedy is the practical trade-off.


**Creating a branch for each value:**

```
for each value v of A*:
    S_v = subset of S where A* = v
```

ID3 creates one branch for each *possible value* of the chosen feature — not just the values that happen to appear in the current subset S, but all values defined for that feature across the full dataset. This distinction matters and creates the next edge case.



**Edge case — empty branch (the highlighted lines):**

```
    if S_v is empty:
        add leaf with majority label of S
```

This fires when a value `v` is a valid value for feature A* but *no example in the current subset S has that value*. This happens naturally as you go deeper into the tree: each split sends examples down different branches, and smaller subtrees progressively stop containing every possible value.

Concrete situation: imagine we are building the "Rain" subtree. It contains {D4, D5, D6, D10, D14}. None of these have Temperature=Hot — all Hot examples (D1, D2, D3, D13) went to the Sunny or Overcast branches earlier. If at some point ID3 decides to split on Temperature within the Rain subtree, it still iterates over all three values: Mild, Cool, and Hot. The first two have examples; Hot has none — S_Hot is empty.

You cannot recurse on an empty set. Instead, ID3 attaches a leaf predicting the majority label of the *current node's* examples (S, not the empty S_Hot). In the Rain subtree, that's 3 Yes vs 2 No → predict **Yes**. The reasoning: we have never seen the combination "Rain + Hot" in training, so our best estimate is the baseline of the Rain subset — whatever label was more common there.

This is a controlled fallback, not a crash. Note carefully that it uses the majority of S (the parent subset), *not* the global dataset.


**Recursive call and feature removal:**

```
    else:
        add subtree = ID3(S_v, Features \ {A*}, TargetAttribute)
```

`Features \ {A*}` means "all features except A*". The chosen feature is *removed* before recursing. Why? Because after splitting on a categorical feature, every example in child subtree S_v has the same value for that feature (they all have A*=v). Splitting on A* again at a lower level would give zero information gain — the distribution of labels doesn't change no matter how you examine A* again. Keeping it in the pool wastes computation and adds unnecessary depth. Removing it also guarantees termination: each recursive call has strictly fewer features than its parent, so the Features set eventually becomes empty.

**Why does the recursion always terminate?** Each call either has a strictly smaller S (converging to the pure-node base case) or strictly fewer Features (converging to the empty-features base case). Both quantities decrease monotonically. The algorithm cannot loop.


**Key properties of ID3:**

- Builds the tree top-down, recursively — each node is built before its children
- Greedy: locally optimal feature at each node, no backtracking
- A feature is used at most once per path from root to leaf (for categorical features)
- Terminates in finite steps: guaranteed by the shrinking Features set
- Does not prune — grows until every leaf is pure or features run out, which overfits on noisy data
- Cannot handle continuous features or missing values (C4.5 and CART fix both)

---

## 4. Worked Example: ID3 on Play Tennis

This is the classic dataset Ross Quinlan himself used to illustrate ID3. We want to predict whether to play tennis given weather conditions.

| Day | Outlook  | Temperature | Humidity | Wind   | Play? |
|-----|----------|-------------|----------|--------|-------|
| D1  | Sunny    | Hot         | High     | Weak   | No    |
| D2  | Sunny    | Hot         | High     | Strong | No    |
| D3  | Overcast | Hot         | High     | Weak   | Yes   |
| D4  | Rain     | Mild        | High     | Weak   | Yes   |
| D5  | Rain     | Cool        | Normal   | Weak   | Yes   |
| D6  | Rain     | Cool        | Normal   | Strong | No    |
| D7  | Overcast | Cool        | Normal   | Strong | Yes   |
| D8  | Sunny    | Mild        | High     | Weak   | No    |
| D9  | Sunny    | Cool        | Normal   | Weak   | Yes   |
| D10 | Rain     | Mild        | Normal   | Weak   | Yes   |
| D11 | Sunny    | Mild        | Normal   | Strong | Yes   |
| D12 | Overcast | Mild        | High     | Strong | Yes   |
| D13 | Overcast | Hot         | Normal   | Weak   | Yes   |
| D14 | Rain     | Mild        | High     | Strong | No    |

**Overall:** 9 Yes, 5 No out of 14 examples.

### Step 1: Compute Entropy of the Full Dataset

$$H(S) = -\frac{9}{14}\log_2\frac{9}{14} - \frac{5}{14}\log_2\frac{5}{14}$$

$$= -(0.643 \times (-0.637)) - (0.357 \times (-1.485)) = 0.410 + 0.530 = \mathbf{0.940 \text{ bits}}$$

### Step 2: Compute Information Gain for Each Feature

**Outlook** (values: Sunny, Overcast, Rain):

- Sunny = {D1:No, D2:No, D8:No, D9:Yes, D11:Yes} → 2 Yes, 3 No
  $H(\text{Sunny}) = -(2/5)\log_2(2/5) - (3/5)\log_2(3/5) = 0.971$
- Overcast = {D3:Yes, D7:Yes, D12:Yes, D13:Yes} → 4 Yes, 0 No
  $H(\text{Overcast}) = 0$ (pure!)
- Rain = {D4:Yes, D5:Yes, D6:No, D10:Yes, D14:No} → 3 Yes, 2 No
  $H(\text{Rain}) = -(3/5)\log_2(3/5) - (2/5)\log_2(2/5) = 0.971$

$$\text{IG}(S, \text{Outlook}) = 0.940 - \frac{5}{14}(0.971) - \frac{4}{14}(0) - \frac{5}{14}(0.971) = 0.940 - 0.347 - 0 - 0.347 = \mathbf{0.246}$$

**Temperature** (values: Hot, Mild, Cool):

- Hot: {D1:No, D2:No, D3:Yes, D13:Yes} → 2 Yes, 2 No → $H = 1.0$
- Mild: {D4:Yes, D8:No, D10:Yes, D11:Yes, D12:Yes, D14:No} → 4 Yes, 2 No → $H = 0.918$
- Cool: {D5:Yes, D6:No, D7:Yes, D9:Yes} → 3 Yes, 1 No → $H = 0.811$

$$\text{IG}(S, \text{Temp}) = 0.940 - \frac{4}{14}(1.0) - \frac{6}{14}(0.918) - \frac{4}{14}(0.811) = \mathbf{0.029}$$

**Humidity** (values: High, Normal):

- High: {D1:No, D2:No, D3:Yes, D4:Yes, D8:No, D12:Yes, D14:No} → 3 Yes, 4 No → $H = 0.985$
- Normal: {D5:Yes, D6:No, D7:Yes, D9:Yes, D10:Yes, D11:Yes, D13:Yes} → 6 Yes, 1 No → $H = 0.592$

$$\text{IG}(S, \text{Humidity}) = 0.940 - \frac{7}{14}(0.985) - \frac{7}{14}(0.592) = 0.940 - 0.493 - 0.296 = \mathbf{0.151}$$

**Wind** (values: Weak, Strong):

- Weak: {D1:No, D3:Yes, D4:Yes, D5:Yes, D8:No, D9:Yes, D10:Yes, D13:Yes} → 6 Yes, 2 No → $H = 0.811$
- Strong: {D2:No, D6:No, D7:Yes, D11:Yes, D12:Yes, D14:No} → 3 Yes, 3 No → $H = 1.0$

$$\text{IG}(S, \text{Wind}) = 0.940 - \frac{8}{14}(0.811) - \frac{6}{14}(1.0) = 0.940 - 0.463 - 0.429 = \mathbf{0.048}$$

**Summary at root:**

| Feature     | IG    |
|-------------|-------|
| Outlook     | **0.246** ← winner |
| Humidity    | 0.151 |
| Wind        | 0.048 |
| Temperature | 0.029 |

**Root node splits on Outlook.**

### Step 3: Recurse on Each Branch

**Branch: Outlook = Overcast** → {D3, D7, D12, D13} all Yes. Pure → **leaf: Yes.**

**Branch: Outlook = Sunny** — subset {D1:No, D2:No, D8:No, D9:Yes, D11:Yes}

$H(\text{Sunny}) = 0.971$. Now compute IG for remaining features on this subset:

| Feature     | IG on Sunny subset |
|-------------|-------------------|
| Humidity    | **0.971** ← (both branches pure!) |
| Temperature | 0.571 |
| Wind        | 0.020 |

Split on **Humidity**:
- Humidity=High: {D1:No, D2:No, D8:No} → all No → **leaf: No**
- Humidity=Normal: {D9:Yes, D11:Yes} → all Yes → **leaf: Yes**

**Branch: Outlook = Rain** — subset {D4:Yes, D5:Yes, D6:No, D10:Yes, D14:No}

$H(\text{Rain}) = 0.971$. Compute IG for remaining features:

| Feature     | IG on Rain subset |
|-------------|------------------|
| Wind        | **0.971** ← (both branches pure!) |
| Temperature | 0.020 |
| Humidity    | 0.020 |

Split on **Wind**:
- Wind=Weak: {D4:Yes, D5:Yes, D10:Yes} → all Yes → **leaf: Yes**
- Wind=Strong: {D6:No, D14:No} → all No → **leaf: No**

### The Final Tree

```
                    Outlook?
          ┌─────────┼─────────┐
       Sunny     Overcast    Rain
          │         │          │
       Humidity?   YES       Wind?
       ┌──┴──┐           ┌────┴────┐
     High  Normal       Weak    Strong
       │      │           │        │
       NO    YES          YES      NO
```

This tree achieves **100% training accuracy** on all 14 examples. To predict a new example, follow the path: check Outlook, then (if needed) Humidity or Wind, and read off the leaf label.

---

## 5. C4.5: Fixing ID3's Weaknesses

ID3, while elegant, has three serious limitations. Quinlan addressed all of them in **C4.5** (1993), which became one of the most-cited ML papers of the 1990s.

### Problem 1: Bias Toward High-Cardinality Features

Consider adding a "Day" column (D1 through D14) to the dataset. This feature has 14 unique values — one per example — so splitting on it creates 14 leaves, each with exactly one example, each perfectly "pure." Its information gain would equal H(S) = 0.940, the maximum possible. But this split is completely useless for generalization: it's just memorizing the training set.

Information gain systematically **favors features with many distinct values**. Any feature that acts as a unique identifier will appear to have maximum information gain.

### Solution: Gain Ratio

C4.5 replaces information gain with **gain ratio**, which normalizes by how much information the feature uses to split in the first place:

$$\text{SplitInfo}(S, A) = -\sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} \log_2 \frac{|S_v|}{|S|}$$

$$\text{GainRatio}(S, A) = \frac{\text{IG}(S, A)}{\text{SplitInfo}(S, A)}$$

SplitInfo is itself an entropy — the entropy of the distribution over branches. A feature with 14 equal-sized branches has SplitInfo = $\log_2 14 = 3.807$, while Outlook (3 unequal branches) has SplitInfo = $-(5/14)\log_2(5/14) - (4/14)\log_2(4/14) - (5/14)\log_2(5/14) = 1.577$.

For our dataset:
- GainRatio(Outlook) = 0.246 / 1.577 = **0.156**
- GainRatio(Humidity) = 0.151 / 1.0 = **0.151** (binary feature: SplitInfo = 1.0)

Outlook still wins, but now a hypothetical unique ID feature ($\text{GainRatio} \approx 0.940/3.807 = 0.247$) is only marginally better. Gain Ratio fixes the unique-ID problem, but introduces a new one: a feature with a very *unequal* split — say 99% of examples go left, 1% go right — has a tiny SplitInfo, so even a negligible IG gets amplified into a large Gain Ratio.

**Concrete example of SplitInfo inflation.** Suppose you have 100 examples and are choosing between two features:

- **Feature A ("Almost Constant"):** 99 examples have value 0, 1 example has value 1. By coincidence, that one outlier example has a different class label, giving a tiny IG of 0.010.
- **Feature B ("Truly Informative"):** Splits 50/50, with a proper IG of 0.100.

Compute SplitInfo for each:

$$\text{SplitInfo}(A) = -\frac{99}{100}\log_2\frac{99}{100} - \frac{1}{100}\log_2\frac{1}{100} = 0.014 + 0.066 = 0.081$$

$$\text{SplitInfo}(B) = -\frac{50}{100}\log_2\frac{50}{100} - \frac{50}{100}\log_2\frac{50}{100} = 1.0$$

Now the Gain Ratios:

$$\text{GainRatio}(A) = \frac{0.010}{0.081} = \mathbf{0.123}$$

$$\text{GainRatio}(B) = \frac{0.100}{1.0} = \mathbf{0.100}$$

Without any guard, Feature A *wins* — despite carrying almost no useful information. It won purely because its lopsided split made SplitInfo tiny, which inflated the ratio.

**The heuristic fix:** C4.5 only computes Gain Ratio for features whose IG is at least as large as the *mean* IG across all features. Here, mean IG = (0.010 + 0.100) / 2 = 0.055. Feature A's IG (0.010) falls below this threshold, so it is excluded from Gain Ratio consideration and treated as if it had low IG. Feature B's IG (0.100) exceeds the mean, so its Gain Ratio is computed normally — and it wins correctly.

### Problem 2: Continuous Features

ID3 only handles categorical features. C4.5 handles **continuous (numeric) features** by finding the best binary threshold. For a continuous feature $A$, C4.5 tries every value between adjacent sorted values as a split point $t$, computing the information gain of the binary split $A \leq t$ vs $A > t$, and picks the best $t$.

More precisely, if the sorted unique values of $A$ are $v_1 < v_2 < \cdots < v_n$, the candidate thresholds are the midpoints $\frac{v_i + v_{i+1}}{2}$ between adjacent values where the class label changes. This makes the search efficient: you only need to try thresholds at class boundaries.

For example, if Temperature (treated as Celsius numbers: 20, 22, 25, 28) splits into {20:No, 22:No, 25:Yes, 28:Yes}, the only meaningful threshold to try is between 22 and 25, i.e., $t = 23.5$.

Unlike ID3, C4.5 can reuse continuous features on different branches (since each use is a different threshold), but typically won't reuse them on the same branch.

### Problem 3: Missing Values

C4.5 handles missing feature values during training using a **probabilistic approach**: when computing the information gain for a feature with some missing values, C4.5 assigns a fractional example to each branch in proportion to the branch sizes seen in non-missing examples. For prediction, a test example with a missing feature value also follows all branches with fractional weights, and the final prediction aggregates across leaf votes weighted by those fractions.

### Pruning in C4.5: Error-Based Pruning

ID3 grows the tree until every leaf is pure, which invariably overfits. C4.5 uses **error-based pruning (EBP)**, which is a post-pruning method — grow the full tree first, then prune.

For each leaf, C4.5 computes a **pessimistic error estimate** using the binomial confidence interval. If a leaf has $n$ training examples and $e$ errors, the observed error is $e/n$, but the upper confidence bound (at 25% significance level, Quinlan's default) is:

$$\text{pessimistic error} = \frac{e + z^2/2 + z\sqrt{e(n-e)/n + z^2/4}}{n + z^2}$$

where $z \approx 0.69$ for the 25% level. This gives a pessimistic estimate of the true error, accounting for small sample sizes. A subtree is pruned (replaced by a leaf with the majority class) if its combined pessimistic error is no worse than the sum of its children's pessimistic errors. This process propagates bottom-up until no more pruning reduces the pessimistic estimate.

---

## 6. CART: Classification and Regression Trees

**CART** was developed by Breiman, Friedman, Olshen, and Stone in 1984 — independently of ID3, and more rigorously. It is the algorithm behind scikit-learn's `DecisionTreeClassifier` and `DecisionTreeRegressor`. Three key differences from ID3/C4.5:

1. **Always binary splits** — even for multi-valued categorical features, CART searches over all possible binary groupings of values.
2. **Gini impurity** for classification (not entropy).
3. **Variance reduction** for regression.

### 6.1 Classification: Gini Impurity

CART chooses the split that maximizes the **Gini gain**:

$$\Delta G = G(S) - \frac{|S_L|}{|S|} G(S_L) - \frac{|S_R|}{|S|} G(S_R)$$

where $G(S) = 1 - \sum_k p_k^2$.

**On the Play Tennis dataset:** $G(S) = 1 - (9/14)^2 - (5/14)^2 = 1 - 0.413 - 0.128 = 0.459$

For Outlook (CART would need to evaluate all binary partitions — e.g., {Sunny} vs {Overcast, Rain}, {Overcast} vs {Sunny, Rain}, {Rain} vs {Sunny, Overcast}):
- Split {Overcast} vs {Sunny, Rain}: Left (4 Yes, 0 No), Right (5 Yes, 5 No)
  - $G_L = 0$, $G_R = 1 - (5/10)^2 - (5/10)^2 = 0.5$
  - $\Delta G = 0.459 - (4/14)(0) - (10/14)(0.5) = 0.459 - 0.357 = 0.102$
- Split {Sunny, Rain} vs {Overcast}: same as above (labels flipped, same Gini) → $\Delta G = 0.102$

CART's Gini gain for the best Outlook binary split is 0.102. The entropy-based IG was 0.246 — different scale, same feature wins.

### 6.2 Regression: Variance Reduction

For regression, CART predicts the **mean** of the training targets in each leaf. The splitting criterion is variance reduction (equivalently, reduction in mean squared error):

$$\Delta \text{MSE} = \text{MSE}(S) - \frac{|S_L|}{|S|}\text{MSE}(S_L) - \frac{|S_R|}{|S|}\text{MSE}(S_R)$$

where $\text{MSE}(S) = \frac{1}{|S|}\sum_{i \in S}(y_i - \bar{y}_S)^2$.

**Worked example:** Four houses with sizes (sq ft) and prices ($K):

| Size | Price |
|------|-------|
| 700  | 150   |
| 1000 | 220   |
| 1300 | 270   |
| 1600 | 340   |

Overall mean = (150+220+270+340)/4 = 245. Overall MSE = [(150−245)² + (220−245)² + (270−245)² + (340−245)²]/4 = (9025 + 625 + 625 + 9025)/4 = **4825**.

Three candidate thresholds: 850, 1150, 1450.

**Threshold = 1150 (Size ≤ 1150 vs Size > 1150):**
- Left = {700:150, 1000:220} → $\bar{y}_L = 185$, $\text{MSE}_L = (35^2 + 35^2)/2 = 1225$
- Right = {1300:270, 1600:340} → $\bar{y}_R = 305$, $\text{MSE}_R = (35^2 + 35^2)/2 = 1225$
- Weighted MSE = (2/4)(1225) + (2/4)(1225) = **1225**
- $\Delta\text{MSE} = 4825 - 1225 = \mathbf{3600}$

**Threshold = 850 (Size ≤ 850 vs Size > 850):**
- Left = {700:150} → $\bar{y}_L = 150$, $\text{MSE}_L = 0$
- Right = {1000:220, 1300:270, 1600:340} → $\bar{y}_R ≈ 276.7$, $\text{MSE}_R ≈ 2422$
- Weighted MSE = (1/4)(0) + (3/4)(2422) = **1817**
- $\Delta\text{MSE} = 4825 - 1817 = 3008$

**Threshold = 1450** is symmetric to 850 → same result.

The **1150 split wins** with the largest variance reduction (3600). The resulting regression tree predicts:
- Size ≤ 1150 → **$185K**
- Size > 1150 → **$305K**

This process continues recursively: within each leaf, if enough examples remain and the split improves things, CART splits again.

### 6.3 Cost-Complexity Pruning

CART uses a principled pruning method called **cost-complexity pruning** (also called "weakest link pruning"). Define the cost-complexity of a tree $T$:

$$R_\alpha(T) = R(T) + \alpha |T|$$

where $R(T)$ is the training error (misclassification rate or MSE), $|T|$ is the number of leaves, and $\alpha \geq 0$ is a regularization parameter. When $\alpha = 0$, we want the full tree. As $\alpha$ increases, we prefer simpler trees more strongly.

The algorithm generates a sequence of trees $T_0 \supset T_1 \supset T_2 \supset \cdots$ by successively removing the subtree that gives the weakest improvement per leaf removed. Cross-validation then selects the optimal $\alpha$ (and thus the optimal tree from the sequence). In scikit-learn this is the `ccp_alpha` hyperparameter.

---

## 7. Overfitting and Pruning

A decision tree that grows until every leaf is pure will **perfectly memorize** the training data. On any dataset with even a small amount of noise, this means the tree is overfit: it has learned the noise, not the signal. A single outlier can create an entire branch just to accommodate it.

Pruning is the primary remedy. There are two families:

### Pre-Pruning (Early Stopping)

Stop growing the tree before it reaches perfect purity. Common criteria:
- **Minimum samples per split:** Don't split a node if it has fewer than $n$ examples (`min_samples_split` in sklearn, default 2 — almost always should be raised).
- **Minimum samples per leaf:** Don't create a leaf with fewer than $n$ examples (`min_samples_leaf`).
- **Maximum depth:** Hard cap on how deep the tree can grow (`max_depth`).
- **Minimum impurity decrease:** Only split if $\Delta G$ (or $\Delta H$) exceeds some threshold.

Pre-pruning is fast but has a flaw: sometimes a split that looks uninformative at the current level enables a very informative split at the next level. This is the **horizon effect** — you stop looking just when it would have paid off to look further.

### Post-Pruning

Grow the full tree first, then prune. This avoids the horizon effect. Post-pruning has access to the full tree's structure and can evaluate the global effect of removing subtrees.

- **C4.5's error-based pruning:** described above (pessimistic error estimate).
- **CART's cost-complexity pruning:** described above (the $\alpha$ sequence + cross-validation).
- **Reduced error pruning (REP):** Use a held-out validation set. Bottom-up, replace each subtree with its majority-class leaf if this doesn't increase validation error. Simple and often effective.

In practice, **maximum depth and minimum samples per leaf are the two most impactful hyperparameters** for sklearn decision trees and should always be tuned via cross-validation.

---

## 8. Comparison: ID3 vs C4.5 vs CART

| Aspect | ID3 | C4.5 | CART |
|--------|-----|------|------|
| Criterion | Information Gain | Gain Ratio | Gini / MSE |
| Split type | Multi-way (all values) | Multi-way | Binary only |
| Continuous features | ✗ | ✓ (threshold search) | ✓ (threshold search) |
| Missing values | ✗ | ✓ (probabilistic) | ✓ (various methods) |
| Pruning | None | Error-based (post) | Cost-complexity (post) + pre |
| Regression | ✗ | ✗ | ✓ |
| Year | 1986 | 1993 | 1984 |
| Practical use today | Rarely (historical) | Legacy codebases | sklearn, XGBoost base |

**Why does CART use binary splits?** Multi-way splits (like ID3's Outlook→3 branches) disperse data across many children, leaving little data per child and making entropy artificially low (small nodes tend toward purity just due to small size). Binary splits are more data-efficient, and any multi-way categorical split can be expressed as a sequence of binary splits.

**Why does CART use Gini instead of entropy?** Speed: Gini needs no logarithms. On large datasets this matters. Performance difference between Gini and entropy is negligible in most cases.

---

## 9. Edge Cases and Failure Modes

**High-cardinality categorical features (with ID3/C4.5):** Zip codes, user IDs, product SKUs all have thousands of unique values. ID3 will eagerly split on these and overfit catastrophically. Gain Ratio partially mitigates this, but CART handles it better via binary partitions (group the values into two subsets).

**Correlated features:** If you have two features that carry identical information, the tree picks one arbitrarily and ignores the other. The "unchosen" one is not useless — it could be a more robust predictor in future data. Trees don't model uncertainty about which feature to use.

**Imbalanced classes:** When one class is rare (e.g., 99% negative, 1% positive), a trivial tree that predicts "negative" at the root achieves 99% accuracy. Decision trees are not immune to this. Solutions: class-weighted splits (use weighted Gini/entropy), oversampling the minority class, or using a different evaluation metric.

**XOR-like problems:** If the correct label is `(A=1 AND B=0) OR (A=0 AND B=1)`, the decision tree must grow multiple levels even for a simple two-feature problem. Linear models fail entirely; trees handle it but require depth ≥ 2. More generally, trees can express any Boolean function — they just may need exponential depth for some functions.

**Axis-aligned boundaries only:** Decision trees always split on a single feature at a time, creating boundaries that are parallel to the coordinate axes. If the true decision boundary is diagonal (e.g., label = 1 if $x_1 + x_2 > 3$), a tree requires many splits to approximate it, while a linear classifier handles it in one step.

**Instability (high variance):** Small changes to the training data can result in a completely different tree structure. This is because the greedy choice of the root feature is highly sensitive to the specific examples present. This instability is the primary motivation for ensembles like Random Forests.

---

## 10. When to Use Decision Trees vs Alternatives

**Use a decision tree when:**
- Interpretability is required and you need to show stakeholders or auditors an explicit set of rules.
- Your features are a mix of categorical and continuous.
- You need a fast inference path (following a tree is O(depth) operations).
- You want a quick baseline before trying more complex models.

**Don't use a single decision tree when:**
- You need high accuracy on complex data — trees overfit and have high variance. Use Random Forests or Gradient Boosted Trees instead.
- Your true decision boundary is oblique (diagonal) — trees need many splits to approximate it.
- You have very noisy labels — the tree will overfit to the noise even with pruning.

**Decision trees vs logistic regression:**
- Trees handle non-linear relationships and interactions natively; logistic regression is linear (though you can add interaction features manually).
- Logistic regression extrapolates smoothly beyond the training range; trees predict a constant per leaf and cannot extrapolate.
- Logistic regression is more stable (lower variance).
- Trees are easier to interpret for non-statisticians.

---

## 11. Connection to Ensembles

A single decision tree is almost never the final model in practice. But the tree is the central component of the two most powerful ensemble methods:

**Random Forest (Breiman, 2001):** Train many trees, each on a bootstrap sample of the data and each considering only a random subset of features at each split. Average (regression) or vote (classification) their predictions. This dramatically reduces variance while keeping bias similar. The feature subsetting ensures trees are different from each other (decorrelated) — correlated trees average poorly.

**Gradient Boosted Trees (Friedman, 1999+):** Train trees sequentially, each one fitting the *residual error* of the previous ensemble. The trees are typically shallow (depth 3–6). This reduces both bias and variance but requires careful regularization. XGBoost, LightGBM, and CatBoost are production implementations and consistently win tabular data competitions.

The key insight: a single decision tree is high-variance (unstable) and moderately low-bias (can represent complex functions with enough depth). Ensembles fix the variance problem while preserving the representational power. If someone asks you to pick between a tree and an ensemble on tabular data, the ensemble wins almost every time.

---

## 12. Industry Applications

**Medical diagnosis and clinical decision support:** Decision trees are often required by regulatory standards when the model must be auditable. A tree that says "if PSA > 4 AND age > 65 AND family history = yes, recommend biopsy" is traceable, challengeable, and defensible. Hospital systems use this for risk stratification and triage protocols.

**Credit scoring and fraud detection:** Banks use decision-tree-based rules in their behavioral scoring systems. The rules must be explainable to regulators (Basel III, Fair Lending laws) and to customers who are denied credit. Gradient Boosted Trees (XGBoost, LightGBM) dominate Kaggle credit-risk competitions; in deployment, the boosted model's predictions may be approximated by a simpler rule set extracted from the tree structure.

**Manufacturing and quality control:** Root cause analysis in production lines often takes the form of a decision tree: which combination of sensor readings predicts a defective output? The tree directly corresponds to a human-interpretable diagnostic checklist.

**E-commerce and recommendation systems:** First-stage filtering (which products to even consider for a user) is often driven by tree-based models because they are fast and handle the mix of categorical and numerical features naturally. LightGBM models predicting click-through rate power large portions of online ad systems.

---

## Summary

Decision trees partition the feature space recursively, guided by an impurity measure that quantifies how mixed the class labels are in each region. The three main algorithms form a clear lineage:

- **ID3** introduced the core greedy recursive split on information gain — elegant but limited (categorical only, no pruning, no continuous features).
- **C4.5** fixed ID3's practical weaknesses: gain ratio corrects the high-cardinality bias, threshold-search handles continuous features, probabilistic handling covers missing values, and error-based pruning controls overfitting.
- **CART** went a different direction: binary splits everywhere, Gini impurity for classification, MSE for regression, and cost-complexity pruning with cross-validation — the version that lives in scikit-learn today.

The real power of decision trees is not in using them alone, but as the building block for **Random Forests** and **Gradient Boosted Trees**, which are among the most accurate and widely deployed models on structured data.
