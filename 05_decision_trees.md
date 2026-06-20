# Decision Trees

**Interactive visualization:** [05_decision_trees_interactive.html](resources/05_decision_trees_interactive.html)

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

In plain English: start at the root with all training examples and all features. Pick the feature that most reduces uncertainty (highest information gain). Split examples into groups by that feature's values — one branch per value. Recurse inside each branch using only the examples that fell into it, and without the feature just used. Stop when a branch has all the same label, or when no features remain.

Read through this once to get the shape of it. The next section runs it on a concrete dataset step-by-step — then we come back and explain every line in detail once you've seen it in action.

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

### Understanding the Algorithm: Line by Line

With the Tennis tree now built, every line of the pseudocode has a concrete referent. Let's trace through each part.

**Inputs: what each call receives**

The function receives: **S** (the current training examples at this node), **Features** (the features still available to split on — starts as all four, shrinks as the tree grows), and **TargetAttribute** (Play Tennis, unchanged throughout).


**Stopping condition 1 — pure node:**

```
if all examples in S have the same label:
    return leaf node with that label
```

The clean exit. You saw this at the Overcast branch: {D3, D7, D12, D13} are all Yes, so ID3 immediately returned a Yes leaf without examining Temperature, Humidity, or Wind at all.


**Stopping condition 2 — ran out of features:**

```
if Features is empty:
    return leaf node with the majority label in S
```

The non-obvious exit. It fires when every available feature has been used but the remaining examples are still a mix of classes. This didn't happen in the Tennis example — the data is clean and every combination of feature values maps to a consistent label. On real noisy data it happens regularly: two examples with *identical feature values* but *different labels* (same weather conditions, different decisions on different days) can never be separated no matter how deep you go. When the last feature is exhausted, ID3 bets on the majority class of whatever is stuck at this node.


**Choosing the best feature:**

```
A* = argmax over A in Features of IG(S, A)
```

You computed this explicitly at each node: at the root, all four IGs were compared and Outlook (0.246) won. Inside the Sunny branch, IG was recomputed on just the five Sunny examples and Humidity (0.971) won. Inside the Rain branch, Wind (0.971) won. Each call recomputes IG from scratch on its local subset — the winner can be a completely different feature at every level.

The word "greedy" means the algorithm picks what looks best *right now* with no look-ahead. It doesn't consider whether this choice leads to better or worse splits two levels down. Finding the globally optimal tree is NP-hard, so greedy is the practical trade-off.


**Creating a branch per value:**

```
for each value v of A*:
    S_v = subset of S where A* = v
```

ID3 iterates over all *possible values* of the chosen feature — not just the values present in the current subset S, but all values defined for that feature across the full dataset. This distinction is what creates the next edge case.


**Edge case — empty branch:**

```
    if S_v is empty:
        add leaf with majority label of S
```

This fires when a value `v` is valid for feature A* but no example in the current subset S actually has that value. It happens naturally as the tree grows: each split disperses examples down different branches, and smaller subtrees stop containing every possible feature value.

Concrete case from this dataset: the Rain subset {D4, D5, D6, D10, D14} has no Temperature=Hot examples — D3 and D13 (Hot) went to Overcast; D1 and D2 (Hot) went to Sunny. If ID3 were to split on Temperature inside the Rain branch, it would create branches for Mild, Cool, and Hot — but S_Hot would be empty. The fix: attach a leaf predicting the majority of S (the Rain subset: 3 Yes vs 2 No → Yes). We have never seen "Rain + Hot" in training, so we default to whatever label was most common in the Rain group overall.

Note: the majority is taken from S (this node's examples), not from the full dataset.


**Recursive call and feature removal:**

```
    else:
        add subtree = ID3(S_v, Features \ {A*}, TargetAttribute)
```

`Features \ {A*}` means all features except A*. After splitting on Outlook, the Sunny subtree never considers Outlook again — every example in it already has Outlook=Sunny, so splitting on it would produce one branch containing everything with zero information gain. Removing the used feature also guarantees termination: each recursive call has one fewer feature available, so Features eventually empties.

**Why is termination guaranteed?** Each call either has a smaller S (converging toward the pure-node base case) or fewer Features (converging toward the empty-features base case). Both decrease monotonically — the recursion cannot loop.


**Key properties of ID3:**

- Builds the tree top-down, recursively — each node is decided before its children
- Greedy: locally optimal feature at each node, no backtracking or global planning
- A feature is used at most once per path from root to leaf
- Terminates in finite steps: guaranteed by the shrinking Features set
- Does not prune — grows until every leaf is pure or features run out, which overfits on noisy data
- Cannot handle continuous features or missing values (C4.5 and CART fix both)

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

On this 14-example dataset, the hypothetical unique ID feature ($\text{GainRatio} \approx 0.940/3.807 = 0.247$) would *still* beat Outlook (0.156). So has Gain Ratio actually fixed anything?

Yes — but the fix is **asymptotic, not absolute**. Notice that:

$$\text{GainRatio(unique ID)} = \frac{H(S)}{\log_2 n}$$

This comes directly from the definitions. A unique-ID feature with $n$ examples creates $n$ branches, each containing one example — perfectly pure, so every child entropy is 0 and $\text{IG} = H(S) - 0 = H(S)$. Each value appears exactly once, so $|S_v|/|S| = 1/n$ for every branch, giving $\text{SplitInfo} = -n \cdot \frac{1}{n}\log_2\frac{1}{n} = \log_2 n$. Dividing: $H(S)/\log_2 n$.

The numerator $H(S)$ is bounded (at most $\log_2 K$ for $K$ classes), while the denominator $\log_2 n$ grows without bound as the number of unique values grows with the dataset. On 14 examples: GainRatio ≈ 0.247. On 1,000 examples: $0.940 / \log_2 1000 \approx 0.094$, which falls below any genuinely informative feature. On 10,000 examples: $\approx 0.071$. The unique-ID advantage collapses as dataset size grows. The Tennis dataset has only 14 rows — too small for the penalty to be decisive — but at realistic production dataset sizes, no true unique-ID feature survives Gain Ratio.

Gain Ratio does, however, introduce a new problem: a feature with a very *unequal* split — say 99% of examples go left, 1% go right — has a tiny SplitInfo, so even a negligible IG gets amplified into a large Gain Ratio.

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

More precisely, C4.5 sorts all unique values $v_1 < v_2 < \cdots < v_n$ and evaluates the binary split $A \leq t$ vs $A > t$ for candidate thresholds at the midpoints between adjacent values. The key efficiency insight: you only need to try midpoints **where the class label changes** between $v_i$ and $v_{i+1}$. If two adjacent values share the same label, any threshold between them produces the exact same partition — the same examples fall left and right — so the IG is identical regardless of which midpoint you pick. Only a label flip between adjacent sorted values creates a genuinely different split worth evaluating.

For example, Temperature (Celsius) with labels {20:No, 22:No, 25:Yes, 28:Yes} has three adjacent pairs. The pair (20→22) is No→No and the pair (25→28) is Yes→Yes — no partition change, skip them. Only (22→25) flips No→Yes, so the sole candidate is $t = 23.5$. C4.5 then computes the IG of the binary split Temperature ≤ 23.5 vs Temperature > 23.5 and uses that as this feature's score in the split selection at this node.

Unlike ID3, which removes a used feature from the candidate set entirely, C4.5 can revisit a continuous feature on different branches — each use commits to a different threshold — but won't split on the same feature twice along the same root-to-leaf path.

### Problem 3: Missing Values

Real datasets have gaps. C4.5 handles missing feature values in two places: while building the tree (training) and when classifying new examples (prediction).

**During training.** Suppose C4.5 is evaluating a split on Humidity at some node with 10 examples, but 2 of them are missing Humidity entirely. Of the 8 non-missing examples, 5 go to the High branch and 3 go to the Normal branch — a 62.5% / 37.5% split. C4.5 doesn't discard the 2 missing examples; instead it sends each one to *both* branches with fractional weight: 0.625 to High and 0.375 to Normal. The effective branch sizes become High = 5 + 2×0.625 = 6.25 and Normal = 3 + 2×0.375 = 3.75. IG is then computed using these fractional counts as if they were real example counts. The intuition: we don't know which branch a missing example belongs to, so we spread it across branches according to what we *do* know from the examples that aren't missing.

**During prediction.** If a new test example is missing Humidity, it can't follow one branch — so C4.5 sends it down *all* branches simultaneously with the same fractional weights (0.625 High, 0.375 Normal). Each branch eventually reaches a leaf with a class vote. The final prediction is a weighted sum of those votes. For example, if the High leaf says Yes and the Normal leaf says No, the score for Yes is 0.625 and for No is 0.375 — the model predicts Yes.

### Pruning in C4.5: Error-Based Pruning

ID3 grows the tree until every leaf is pure, which invariably overfits. C4.5 uses **error-based pruning (EBP)**, which is a post-pruning method — grow the full tree first, then prune.

The pruning step walks the tree bottom-up. At each internal node it asks: *would replacing this entire subtree with a single leaf make things worse?* If not, prune — swap the subtree out for a leaf that predicts the majority class of all the examples that fell here. To answer that question, C4.5 needs a way to estimate how each leaf will perform on **unseen** data, not just on the training set it was built from. That estimated future error is what drives every pruning decision.

**Why raw training error isn't enough.** A fully-grown tree often ends up with many tiny leaves — sometimes just 2 or 3 examples each — all perfectly pure on the training set. On training data these leaves look flawless. But a leaf built from 2 examples might just happen to have the same label by coincidence; it is far less trustworthy than a leaf built from 50 examples with a similarly low error rate. The trouble is that raw training error cannot tell them apart — 0 errors out of 2 looks just as good as 0 errors out of 50. If we compared subtrees using raw training error, the subtree (with its many tiny pure leaves) would always tie or beat the merged leaf, so we'd never prune anything. We need a measure that penalizes small, fragile leaves.

**The pessimistic error estimate.** C4.5 replaces the observed error rate with the upper bound of a confidence interval — an estimate of how bad the true error on unseen data could plausibly be. For a leaf with $n$ training examples and $e$ errors ($z \approx 0.69$, Quinlan's default corresponding to 75% confidence):

$$\text{pessimistic error} = \frac{e + z^2/2 + z\sqrt{e(n-e)/n + z^2/4}}{n + z^2}$$

**Concrete example.** A leaf with $n = 5$ examples and $e = 0$ errors looks perfect — 0% observed error. Plug in:

$$= \frac{0 + 0.238 + 0.69\sqrt{0 + 0.119}}{5 + 0.476} = \frac{0.476}{5.476} \approx 0.087$$

C4.5 estimates this leaf will make about **8.7% errors** on unseen data despite being pure, because 5 examples is a tiny sample to trust. Run the same formula with $n = 50, e = 0$ and you get $\approx 0.9\%$ — a much smaller penalty for the same purity, because 50 examples is more convincing.

**The pruning decision.** EBP works bottom-up. At each internal node, C4.5 compares two options:

- **Keep the subtree:** sum up (pessimistic error rate × leaf size) across every leaf below this node.
- **Replace with a single leaf:** compute the pessimistic error of one merged leaf covering all those same examples.

If the merged leaf's total pessimistic errors is no larger than the subtree's sum, prune — the subtree is adding complexity without earning it in terms of expected real-world accuracy. After pruning a node, its parent is re-evaluated, and this propagates upward until nothing is left to prune.

---

## 6. CART: Classification and Regression Trees

**CART** was developed by Breiman, Friedman, Olshen, and Stone in 1984 — independently of ID3, and more rigorously. It is the algorithm behind scikit-learn's `DecisionTreeClassifier` and `DecisionTreeRegressor`. Three key differences from ID3/C4.5:

1. **Always binary splits** — even for multi-valued categorical features, CART searches over all possible binary groupings of values.
2. **Gini impurity** for classification (not entropy).
3. **Variance reduction** for regression.

### 6.1 Classification: Gini Impurity

CART chooses the split that maximizes the **Gini gain**:

$$\Delta G = G(S) - \frac{|S_L|}{|S|} G(S_L) - \frac{|S_R|}{|S|} G(S_R)$$

where $G(S) = 1 - \sum_k p_k^2$, $S_L$ and $S_R$ are left and right sub-sets respectively.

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
- Trees handle non-linear relationships and interactions natively; logistic regression is linear (though you can add interaction features manually in pre-processing step, e.g. Outlook_Sunny x Humidity_High or sq.ft. x year_built).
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

## 13. Practical Implementation

We'll train a CART decision tree on the **Wisconsin Breast Cancer** dataset — 569 tumor measurements, each labeled malignant (0) or benign (1). The goal: diagnose tumors from 30 numerical features (radius, texture, concavity, etc. measured from cell images). It's a clean binary classification problem with a meaningful real-world interpretation, which makes the tree's rules easy to sanity-check.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np

data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names
class_names = data.target_names          # ['malignant', 'benign']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)
clf.fit(X_train, y_train)

y_prob = clf.predict_proba(X_test)[:, 1]
print(f"Training accuracy : {accuracy_score(y_train, clf.predict(X_train)):.3f}")
print(f"Test accuracy     : {accuracy_score(y_test,  clf.predict(X_test)):.3f}")
print(f"AUC-ROC           : {roc_auc_score(y_test, y_prob):.4f}")
print()
print(export_text(clf, feature_names=list(feature_names)))

importances = clf.feature_importances_
indices = np.argsort(importances)[::-1]
print("Top 5 feature importances:")
for i in range(5):
    print(f"  {feature_names[indices[i]]:<35} {importances[indices[i]]:.3f}")

print()
print(classification_report(y_test, clf.predict(X_test), target_names=class_names))
```

**Output:**

```
Training accuracy : 0.963
Test accuracy     : 0.947
AUC-ROC           : 0.9835

|--- worst radius <= 16.80
|   |--- worst concave points <= 0.14
|   |   |--- area error <= 38.60
|   |   |   |--- class: 1
|   |   |--- area error >  38.60
|   |   |   |--- class: 1
|   |--- worst concave points >  0.14
|   |   |--- worst texture <= 25.62
|   |   |   |--- class: 1
|   |   |--- worst texture >  25.62
|   |   |   |--- class: 0
|--- worst radius >  16.80
|   |--- worst texture <= 19.39
|   |   |--- class: 1
|   |--- worst texture >  19.39
|   |   |--- texture error <= 1.87
|   |   |   |--- class: 0
|   |   |--- texture error >  1.87
|   |   |   |--- class: 0

Top 5 feature importances:
  worst radius                        0.790
  worst concave points                0.131
  worst texture                       0.070
  area error                          0.007
  texture error                       0.001

              precision    recall  f1-score   support

   malignant       0.93      0.93      0.93        42
      benign       0.96      0.96      0.96        72

    accuracy                           0.95       114
   macro avg       0.94      0.94      0.94       114
weighted avg       0.95      0.95      0.95       114
```

**Line-by-line explanation:**

`load_breast_cancer()` — sklearn's built-in dataset loader. Returns a Bunch object with `.data` (569×30 float array), `.target` (0=malignant, 1=benign), `.feature_names`, and `.target_names`. No download needed.

`train_test_split(..., stratify=y)` — `stratify=y` ensures the class ratio is preserved in both splits. Without it, a random split might put disproportionately more malignant or benign cases in the test set, giving an unreliable accuracy estimate. With 80/20 split: 455 training, 114 test examples.

`DecisionTreeClassifier(max_depth=3, min_samples_leaf=10)` — two key regularization choices:
- `max_depth=3` caps the tree at 3 levels. Without it, sklearn grows the tree until every leaf is pure — 100% training accuracy, severe overfitting. Three levels is enough to capture the main structure while staying readable (7 leaves).
- `min_samples_leaf=10` forbids any leaf from having fewer than 10 examples. This prevents the tree from chasing single outliers deep in the data.

`random_state=42` — CART's tie-breaking (when two features have equal Gini gain) is deterministic only when the random state is fixed. Set this for reproducibility.

**ROC curve & AUC score:** Accuracy is computed at one fixed threshold (0.5 by default) — but a classifier outputs a probability score, and different applications need different thresholds. A cancer screener wants to catch every malignant case and will tolerate false positives; a spam filter is the opposite. The **ROC curve** (Receiver Operating Characteristic) is a graph that visualizes this trade-off: sweep the threshold from 1.0 down to 0.0, and at each value record the **true positive rate** (TPR = fraction of actual malignant cases caught) and the **false positive rate** (FPR = fraction of benign cases wrongly flagged). Plot TPR on the Y-axis vs FPR on the X-axis — that curve is the ROC. A perfect classifier hugs the top-left corner (TPR=1, FPR=0 simultaneously); a random classifier falls on the diagonal.

**AUC** (Area Under the Curve) collapses the whole ROC curve into one number: the area under it, between 0 and 1. When people write "AUC" alone in ML they almost always mean AUC-ROC specifically — "AUC" is just the shorthand. (There is also AUC-PR, the area under the precision-recall curve, which is preferred when classes are heavily imbalanced, but that is a separate metric.) A high AUC tells you the model reliably ranks the positive class above the negative class — in our case, benign (class 1) above malignant (class 0) — summarized across all possible thresholds.

The most useful way to read AUC is through **ranking**. Ranking matters because in practice you often don't classify — you prioritize. A hospital with 1000 patients and 50 biopsy slots doesn't need a yes/no per patient; it needs the highest-risk cases sorted to the top. AUC directly measures this: take every malignant–benign pair and ask whether the model scored the benign case higher than the malignant one. Our 0.9835 means in 98.35% of such pairs it does — the malignant cases reliably sink to the bottom of the ranked list, which is exactly where you want them so they surface first when you flip the order by risk. Note that ranking and predicting are different. Ranking orders cases by score without assigning a label — useful when you prioritize rather than decide. Most real systems use **soft classification**: output a label and a confidence score together, so you get a decision ("malignant") alongside how sure the model is ("82%"). Hard classification — label only, score discarded — is the least useful of the three. One caveat: AUC can be perfect while the model is not confident at all — a model that scores all benign cases 0.51 and all malignant cases 0.49 has AUC = 1.0 but barely any conviction. AUC measures separation, not the magnitude of that confidence.

![ROC Curves](resources/images/05_roc_curves.png)

**Reading the training vs test accuracy:** 0.963 training vs 0.947 test — a gap of only 1.6 percentage points. This is a healthy sign. A fully grown tree typically shows 1.000 training / ~0.920 test (larger gap = more overfitting). The `max_depth` and `min_samples_leaf` constraints did their job.

**Reading the tree output:** each `|---` is one level of depth. `class: 1` is benign, `class: 0` is malignant. The root splits on `worst radius <= 16.80` — tumors with a small worst-case radius are mostly benign, which matches medical intuition (larger tumors tend to be more dangerous). Within the large-radius branch, `worst texture > 19.39` further separates malignant cases. The tree has learned a clinically plausible set of rules from data alone.

**Feature importances:** `worst radius` has importance 0.790, meaning it accounts for 79% of the total Gini gain across all splits. This is the weighted sum of Gini reductions at every node where the feature was used, normalized to sum to 1. High importance does not mean the feature is independently sufficient — it means it was the most useful for splitting in this particular tree structure.

**Reading the classification report:**
- `precision` for malignant = 0.93 — of all tumors the model called malignant, 93% actually were.
- `recall` for malignant = 0.93 — of all truly malignant tumors, the model caught 93%.
- In medical screening, recall (catching real cases) is usually more critical than precision (avoiding false alarms). Here they happen to be equal, but in a real deployment you would tune the decision threshold to favor recall for the malignant class, accepting more false positives in exchange for missing fewer cancers.

---

## Summary

Decision trees partition the feature space recursively, guided by an impurity measure that quantifies how mixed the class labels are in each region. The three main algorithms form a clear lineage:

- **ID3** introduced the core greedy recursive split on information gain — elegant but limited (categorical only, no pruning, no continuous features).
- **C4.5** fixed ID3's practical weaknesses: gain ratio corrects the high-cardinality bias, threshold-search handles continuous features, probabilistic handling covers missing values, and error-based pruning controls overfitting.
- **CART** went a different direction: binary splits everywhere, Gini impurity for classification, MSE for regression, and cost-complexity pruning with cross-validation — the version that lives in scikit-learn today.

The real power of decision trees is not in using them alone, but as the building block for **Random Forests** and **Gradient Boosted Trees**, which are among the most accurate and widely deployed models on structured data.
