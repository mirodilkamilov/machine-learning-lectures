# Naive Bayes

**Interactive explorer:** [resources/04_naive_bayes_interactive.html](resources/04_naive_bayes_interactive.html)

---

## 1. Intuition and Motivation

Imagine your email inbox. A new message arrives with the subject *"WINNER!! claim your free prize now"*. Before you read a single word carefully, some part of your brain has already made a bet: *this is probably spam*. How? You have seen thousands of emails. You know that words like "free", "prize", and "winner" show up far more often in spam than in real mail. You also know that, in general, most of your mail is **not** spam — so you start from a baseline suspicion and then let the words push that suspicion up or down. You are combining a **prior belief** ("most mail is legitimate") with **evidence** ("but these particular words scream spam") to reach a **posterior belief** ("on balance, this one is spam"). That is exactly what a Naive Bayes classifier does, and it does it with arithmetic you could do on paper.

This combine-prior-with-evidence move is the engine of the whole method, so it is worth naming the three quantities now in plain English, before any symbols appear. The **prior** is what you believe before looking at the features — here, how common spam is in general. The **likelihood** is how typical the observed features are *for each class* — how often "free" appears given that a message is spam, versus given that it is legitimate. The **posterior** is the updated belief after combining the two — the probability the message is spam *given* the words it actually contains. Naive Bayes is just a disciplined recipe for turning priors and likelihoods into posteriors and then picking the class with the highest posterior.

**But why do we need this when we already have logistic regression, k-NN, and decision trees?** Each of those has a specific weakness that Naive Bayes sidesteps.

*Logistic regression* learns a decision boundary by iterating gradient descent over the whole dataset many times. It is **discriminative**: it models the boundary between classes directly and needs a reasonable amount of data to fit its weights well. When you have only a handful of labelled examples, or thousands of features (every word in a vocabulary) and not many documents, logistic regression's weights are poorly estimated and it overfits. Naive Bayes, by contrast, needs only to count how often each feature co-occurs with each class — one pass over the data, no iteration — and it gives sensible answers even when data is scarce relative to the number of features.

*k-Nearest Neighbors* builds no model at all; it memorizes the training set and, at prediction time, searches for the closest stored examples. In a 50,000-word vocabulary, every document is a sparse vector in a 50,000-dimensional space where "closest" becomes almost meaningless (the curse of dimensionality) and the search is slow. Naive Bayes collapses all that training data into a compact table of probabilities and predicts in microseconds.

*Decision trees* discover feature interactions by splitting recursively, but a single tree is high-variance and a full ensemble is heavyweight. For high-dimensional, sparse problems like text — where the signal is spread thinly across thousands of weakly-informative words rather than concentrated in a few decisive splits — a tree wastes its capacity choosing one word at a time, while Naive Bayes naturally aggregates weak evidence from *all* words at once.

The price Naive Bayes pays for this speed and data-efficiency is one bold assumption: it treats every feature as **conditionally independent of every other feature, given the class**. This is almost never literally true — the words "machine" and "learning" are obviously correlated — which is why the method is called *naive*. The remarkable empirical fact, which we will explain in Section 8, is that the classifier often works extremely well anyway. Naive Bayes was the workhorse behind the first generation of practical spam filters precisely because it is fast, tiny, updatable on the fly, and surprisingly accurate.

One more framing that will pay off later: Naive Bayes is a **generative** model. Instead of drawing a boundary between classes, it learns, for each class, a story of how the data for that class is generated — *"spam emails tend to contain these words with these frequencies."* To classify a new point it asks each class's story, *"how likely were you to have produced this?"*, weights the answers by how common each class is, and picks the winner. That generative stance is the deepest difference from logistic regression, and the two turn out to be a matched pair, as Section 9 explains.

---

## 2. Background: Bayes' Theorem

Before you can understand the classifier, you need the single probability identity it is built on. Everything else is bookkeeping on top of this.

Start with **conditional probability**. The notation $P(A \mid B)$ means "the probability of $A$ given that $B$ is known to be true." Its definition is

$$P(A \mid B) = \frac{P(A, B)}{P(B)}$$

*In words:* the chance that both $A$ and $B$ happen, divided by the chance that $B$ happens at all — i.e. among all the times $B$ occurs, what fraction also have $A$. Here $P(A, B)$ (read "$A$ and $B$") is the **joint probability** that both events occur together.

Because "$A$ and $B$" is the same event as "$B$ and $A$", we can write that joint probability two ways: $P(A, B) = P(A \mid B)\,P(B)$ and also $P(A, B) = P(B \mid A)\,P(A)$. Setting these two expressions equal and dividing through by $P(B)$ gives **Bayes' theorem**:

$$P(A \mid B) = \frac{P(B \mid A)\, P(A)}{P(B)}$$

*In words:* to flip a conditional probability around — to turn "probability of evidence given a cause" into "probability of the cause given the evidence" — multiply by how common the cause is on its own, and divide by how common the evidence is on its own.

Now rename the symbols to match classification. Let $y$ be the **class label** (e.g. *spam* or *not-spam*) and let $\mathbf{x} = (x_1, x_2, \ldots, x_d)$ be the **feature vector** — the $d$ measured attributes of one example (e.g. which words appear). Bayes' theorem becomes

$$\underbrace{P(y \mid \mathbf{x})}_{\text{posterior}} = \frac{\overbrace{P(\mathbf{x} \mid y)}^{\text{likelihood}} \cdot \overbrace{P(y)}^{\text{prior}}}{\underbrace{P(\mathbf{x})}_{\text{evidence}}}$$

Each piece has a name and a plain meaning. The **posterior** $P(y \mid \mathbf{x})$ is what we ultimately want: how probable is class $y$, now that we have seen features $\mathbf{x}$? The **prior** $P(y)$ is the base rate of class $y$ before looking at any features. The **likelihood** $P(\mathbf{x} \mid y)$ is how probable these particular features are if the example really belongs to class $y$. The **evidence** $P(\mathbf{x})$ is how probable the features are overall, across all classes — it is the normalizing constant that makes the posteriors over all classes sum to 1.

### The MAP decision rule

We rarely need the exact posterior number; we need to *decide* a class. The decision is to pick whichever class has the largest posterior probability. This is the **Maximum A Posteriori (MAP)** rule:

$$\hat{y} = \arg\max_{y} \; P(y \mid \mathbf{x}) = \arg\max_{y} \; \frac{P(\mathbf{x} \mid y)\, P(y)}{P(\mathbf{x})}$$

*In words:* among all candidate classes, choose the one for which "how typical these features are for the class" times "how common the class is" is largest.

Here comes the first simplification that makes the whole method practical. The denominator $P(\mathbf{x})$ does not depend on $y$ — it is the same number whichever class we are scoring. Since we are only comparing classes against each other to find the maximum, a constant positive factor shared by all of them cannot change *which* one is largest. So we drop it:

$$\hat{y} = \arg\max_{y} \; P(\mathbf{x} \mid y)\, P(y)$$

*In words:* to decide the class we only need the numerator — likelihood times prior. We compute $P(\mathbf{x})$ later, and only if we actually want a calibrated probability rather than just the winning label.

This is as far as plain Bayes takes us. The remaining obstacle is the likelihood $P(\mathbf{x} \mid y)$, and dealing with it is where "naive" enters.

---

## 3. From Bayes to *Naive* Bayes

The term $P(\mathbf{x} \mid y) = P(x_1, x_2, \ldots, x_d \mid y)$ is the probability of seeing *this exact combination* of all $d$ feature values together, within class $y$. The trouble is estimating it from data.

Suppose each of the $d$ features is binary. A specific class $y$ can produce $2^d$ distinct feature vectors, and to know the full joint distribution you would need a probability for each — that is $2^d - 1$ free numbers per class (the last is fixed because they sum to 1). With just $d = 30$ binary features that is over a billion parameters per class. You would need to have *seen* each combination many times to estimate its probability, but most combinations never appear even once in any realistic dataset. The full joint likelihood is simply not learnable from a finite sample. This is the wall that plain Bayes hits.

### The conditional independence assumption

Naive Bayes smashes through the wall with one assumption: **given the class, the features are mutually independent.** Formally, conditional independence lets a joint probability factor into a product of individual ones:

$$P(x_1, x_2, \ldots, x_d \mid y) = \prod_{j=1}^{d} P(x_j \mid y)$$

*In words:* the probability of the whole feature vector, given the class, equals the product of the probabilities of each feature value on its own, given the class — as if, once you fix the class, knowing one feature tells you nothing extra about any other.

The symbol $\prod_{j=1}^{d}$ is just a product (the multiplicative cousin of $\sum$): multiply together the $d$ terms $P(x_1 \mid y), P(x_2 \mid y), \ldots, P(x_d \mid y)$.

Count the savings. Instead of $2^d - 1$ numbers per class we now need only $d$ numbers per class — one probability per feature. For $d = 30$ that is 30 parameters per class instead of a billion. Each is easy to estimate: $P(x_j \mid y)$ is just "in the training data, among examples of class $y$, how often did feature $j$ take this value?" — a single count divided by a single total.

Plugging the factorization into the MAP rule gives the **Naive Bayes classifier** in its final form:

$$\boxed{\;\hat{y} = \arg\max_{y} \; P(y) \prod_{j=1}^{d} P(x_j \mid y)\;}$$

*In words:* to classify, take each class, multiply its base rate by the per-feature likelihoods of everything you observed, and pick the class with the largest product.

### Why move to log-space

There is a numerical landmine in that product. Each $P(x_j \mid y)$ is between 0 and 1, and we multiply hundreds or thousands of them (one per word, in text). The product underflows — it shrinks below the smallest number a computer can represent (around $10^{-308}$ for a 64-bit float) and silently becomes exactly 0, destroying the comparison. The fix is to take logarithms. Because $\log$ is **monotonically increasing**, the class that maximizes the product also maximizes its log, so the argmax is unchanged. And $\log$ turns the product into a sum:

$$\hat{y} = \arg\max_{y} \left[\, \log P(y) + \sum_{j=1}^{d} \log P(x_j \mid y) \,\right]$$

*In words:* add the log-prior to the sum of log-likelihoods, and pick the class with the largest total. Sums of moderate negative numbers (each $\log P$ is negative but well-scaled) never underflow, so this is what every real implementation computes.

---

## 4. Algorithm Overview

There are two phases: **training**, which fills in a table of probabilities by counting, and **prediction**, which looks up that table for a new example.

```
function TRAIN(dataset D with examples (x, y)):
    for each class y:
        P(y) = (# examples with label y) / (total # examples)        # priors
        for each feature j:
            for each value v that feature j can take:
                P(x_j = v | y) = (# class-y examples with x_j = v)
                                 / (# class-y examples)               # likelihoods
    return the tables P(y) and P(x_j = v | y)

function PREDICT(new example x = (x_1, ..., x_d)):
    for each class y:
        score(y) = log P(y)
        for each feature j:
            score(y) += log P(x_j | y)
    return the class y with the largest score(y)
```

Read through this once to get the shape of it. Training is nothing but counting; prediction is nothing but adding up logs of those counts. The worked example below runs it step by step on a real dataset — then we return and explain every line, including the one subtle bug (a zero count) that this naive version contains.

---

## 5. Worked Example: Play Tennis

We reuse the **Play Tennis** dataset from the Decision Trees chapter, both because you already know it and because it lets us contrast the two methods on identical data. The Decision Trees chapter carved this dataset into hard if-then splits; here we will instead compute a probability. We want to predict whether to play tennis given the weather.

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

The query we want to classify is a new day:

$$\mathbf{x} = (\text{Outlook}=\text{Sunny},\; \text{Temperature}=\text{Cool},\; \text{Humidity}=\text{High},\; \text{Wind}=\text{Strong})$$

**Step 1 — Priors.** There are 14 days: 9 are *Yes* and 5 are *No*.

$$P(\text{Yes}) = \frac{9}{14} \approx 0.643, \qquad P(\text{No}) = \frac{5}{14} \approx 0.357$$

**Step 2 — Likelihoods for class *Yes*** (the 9 days D3, D4, D5, D7, D9, D10, D11, D12, D13). We count how many of these 9 days match each queried feature value.

- Outlook=Sunny among the *Yes* days: D9, D11 → $P(\text{Sunny} \mid \text{Yes}) = \tfrac{2}{9} \approx 0.222$
- Temperature=Cool among *Yes*: D5, D7, D9 → $P(\text{Cool} \mid \text{Yes}) = \tfrac{3}{9} \approx 0.333$
- Humidity=High among *Yes*: D3, D4, D12 → $P(\text{High} \mid \text{Yes}) = \tfrac{3}{9} \approx 0.333$
- Wind=Strong among *Yes*: D7, D11, D12 → $P(\text{Strong} \mid \text{Yes}) = \tfrac{3}{9} \approx 0.333$

**Step 3 — Likelihoods for class *No*** (the 5 days D1, D2, D6, D8, D14).

- Outlook=Sunny among the *No* days: D1, D2, D8 → $P(\text{Sunny} \mid \text{No}) = \tfrac{3}{5} = 0.600$
- Temperature=Cool among *No*: D6 → $P(\text{Cool} \mid \text{No}) = \tfrac{1}{5} = 0.200$
- Humidity=High among *No*: D1, D2, D8, D14 → $P(\text{High} \mid \text{No}) = \tfrac{4}{5} = 0.800$
- Wind=Strong among *No*: D2, D6, D14 → $P(\text{Strong} \mid \text{No}) = \tfrac{3}{5} = 0.600$

**Step 4 — Score each class** (prior times the four likelihoods).

$$
\begin{aligned}
\text{score}(\text{Yes}) &= \frac{9}{14} \cdot \frac{2}{9} \cdot \frac{3}{9} \cdot \frac{3}{9} \cdot \frac{3}{9} \\
&= 0.643 \times 0.222 \times 0.333 \times 0.333 \times 0.333 \\
&= 0.00529
\end{aligned}
$$

$$
\begin{aligned}
\text{score}(\text{No}) &= \frac{5}{14} \cdot \frac{3}{5} \cdot \frac{1}{5} \cdot \frac{4}{5} \cdot \frac{3}{5} \\
&= 0.357 \times 0.600 \times 0.200 \times 0.800 \times 0.600 \\
&= 0.02057
\end{aligned}
$$

**Step 5 — Decide and normalize.** Since $0.02057 > 0.00529$, the prediction is **No** — do not play. These two numbers are not probabilities yet (they don't sum to 1) because we dropped the evidence $P(\mathbf{x})$. To recover the actual posterior we divide each score by their sum, which *is* $P(\mathbf{x})$:

$$P(\text{No} \mid \mathbf{x}) = \frac{0.02057}{0.02057 + 0.00529} = \frac{0.02057}{0.02586} \approx 0.795$$

$$P(\text{Yes} \mid \mathbf{x}) = \frac{0.00529}{0.02586} \approx 0.205$$

So Naive Bayes predicts **No** with about **79.5%** confidence. Notice what we got that a decision tree did not: not just a label, but a graded probability. The dataset is genuinely borderline for this query, and the model says so.

**Step 6 — How a computer actually does Step 5 (log-sum-exp).** Everything above is the *theory*: multiply probabilities, then divide by their sum. With four features the numbers stay large enough that this works verbatim. But **production code never runs Step 5 as written** — with hundreds of features each product underflows to exactly $0$, and the normalization becomes the undefined $\tfrac{0}{0+0}$. So real implementations stay in log-space (where the scores are the moderate negatives $\log\,\text{score}(\text{No}) = -3.884$ and $\log\,\text{score}(\text{Yes}) = -5.242$) all the way through normalization. The snag: normalizing means *adding* the scores, but log-space stores their *logs*, and $\log(a+b)$ has no clean form. The **log-sum-exp trick** is the fix: factor out the largest log-score $m$ before exponentiating,

$$\log P(\mathbf{x}) = \log\sum_k e^{s_k} = m + \log\sum_k e^{\,s_k - m}, \qquad m = \max_k s_k$$

*In words:* subtract the biggest log-score from every term before taking $e^{\,\cdot}$. That makes every exponent $\le 0$, so each $e^{\,s_k - m}$ is safely in $(0,1]$ — the largest is exactly $e^0=1$, so the sum can neither overflow nor underflow to zero. Here $m = -3.884$, giving $\log P(\mathbf{x}) = -3.884 + \log(1 + e^{-1.358}) = -3.655$, and $P(\text{No}\mid\mathbf{x}) = e^{-3.884 - (-3.655)} = e^{-0.229} = 0.795$ — the same answer as Step 5, but reached without ever forming a number that could collapse to zero.

---

## 6. The Mechanisms in Detail

Now that you have seen the algorithm produce an answer, here is *why* each step is what it is.

### Estimating the priors and likelihoods (maximum likelihood)

Every probability we used was a count divided by a total — for example $P(\text{Sunny} \mid \text{Yes}) = 2/9$. That ratio is not arbitrary; it is the **maximum likelihood estimate (MLE)** of the underlying probability. If you assume each *Yes* day independently shows Sunny with some unknown fixed probability $\theta$, then the value of $\theta$ that makes the observed data (2 Sunny out of 9) most probable is exactly $2/9$. The same logic gives the priors: $P(\text{Yes}) = 9/14$ is the MLE of the class base rate. So "just count the fractions" is not a shortcut — it is the provably optimal estimate under the model's assumptions, which is why training needs only a single counting pass.

### Why we were allowed to drop $P(\mathbf{x})$

We discarded the denominator in Step 4 and only restored it in Step 5. This is safe for *deciding* the class because $P(\mathbf{x})$ is identical for *Yes* and *No* — it does not mention $y$ at all — so it scales both scores by the same factor and cannot change which is larger. We only need it when we want a number that reads as a probability, and even then it is free: $P(\mathbf{x}) = \sum_y P(\mathbf{x} \mid y) P(y)$ is just the sum of the scores we already computed. This is why the normalization in Step 5 used the sum $0.02057 + 0.00529$.

### The zero-frequency problem

The naive counting recipe has a dangerous failure mode. Suppose the query had been Outlook=**Overcast** with class *No*. Look at the table: **every** Overcast day (D3, D7, D12, D13) is a *Yes*. So among the 5 *No* days, Overcast appears 0 times, giving

$$P(\text{Overcast} \mid \text{No}) = \frac{0}{5} = 0$$

Because the class score is a *product*, this single zero annihilates the entire score for *No* — $\text{score}(\text{No}) = P(\text{No}) \cdot 0 \cdot (\ldots) = 0$ — no matter how strongly the other three features point to *No*. One unseen feature-value combination vetoes the whole class. This is absurd: never having *observed* Overcast-and-No in 14 days does not mean it is *impossible*. The estimate is too confident because the sample is small.

### Laplace (additive) smoothing

The cure is to pretend we saw every feature value a little bit, even ones we didn't. **Laplace smoothing** (also called additive smoothing) adds a small constant $\alpha$ to every count:

$$P(x_j = v \mid y) = \frac{(\text{count of } x_j = v \text{ in class } y) + \alpha}{N_y + \alpha\, V_j}$$

*In words:* add $\alpha$ to the numerator so no count is ever zero, and add $\alpha$ once for **each** of the feature's possible values to the denominator so the probabilities across those values still sum to 1. Here $N_y$ is the number of training examples in class $y$, and $V_j$ is the number of distinct values feature $j$ can take. The most common choice is $\alpha = 1$ ("add-one smoothing"); smaller $\alpha$ smooths less.

Apply it to the problematic term. Outlook has $V = 3$ possible values (Sunny, Overcast, Rain) and the *No* class has $N_{\text{No}} = 5$ days, so with $\alpha = 1$:

$$P(\text{Overcast} \mid \text{No}) = \frac{0 + 1}{5 + 1 \cdot 3} = \frac{1}{8} = 0.125$$

Now it is small but nonzero — the class can survive an unfamiliar feature value, downweighted but not destroyed. For comparison, the previously computed $P(\text{Sunny} \mid \text{No}) = 3/5$ becomes $\frac{3+1}{5+3} = \frac{4}{8} = 0.5$ under the same smoothing: the well-supported estimates barely move, while the zero is rescued. Smoothing is essentially a weak prior that says "everything is at least a little possible," and it is mandatory in any real implementation — especially for text, where most words are absent from most documents.

---

## 7. The Three Main Variants

Naive Bayes is a *template*, not a single algorithm. The factorization $P(\mathbf{x} \mid y) = \prod_j P(x_j \mid y)$ is fixed, but you still must choose a probability model for each individual feature $P(x_j \mid y)$. That choice depends on what the features *are*, and it gives three standard variants.

### Multinomial Naive Bayes (counts — the text classic)

When features are **counts** — most famously, how many times each vocabulary word appears in a document — we use the multinomial model. The likelihood of a word $w$ given class $y$ is its smoothed relative frequency across all words in that class's training documents:

$$P(w \mid y) = \frac{N_{w,y} + \alpha}{N_y + \alpha\, |V|}$$

where $N_{w,y}$ is the total number of times word $w$ appears across all class-$y$ documents, $N_y$ is the total word count in class $y$, and $|V|$ is the vocabulary size. A document's likelihood is then the product of $P(w \mid y)$ over every word occurrence (so repeated words count repeatedly).

Let us run it fully on a tiny spam dataset of four documents.

| Doc | Text                 | Class |
|-----|----------------------|-------|
| 1   | send money now       | spam  |
| 2   | money money please   | spam  |
| 3   | see you tomorrow     | ham   |
| 4   | lunch tomorrow       | ham   |

The vocabulary is {send, money, now, please, see, you, tomorrow, lunch}, so $|V| = 8$. Priors: 2 spam and 2 ham documents, so $P(\text{spam}) = P(\text{ham}) = \tfrac{1}{2}$.

Count the tokens. The **spam** class has tokens *send, money, money, money, now, please* — that is $N_{\text{spam}} = 6$ tokens, with money appearing 3 times, and send, now, please once each. The **ham** class has *see, you, tomorrow, lunch, tomorrow* — that is $N_{\text{ham}} = 5$ tokens, with tomorrow appearing twice and see, you, lunch once each.

Now classify the query **"money now"** with add-one smoothing ($\alpha = 1$, $|V| = 8$).

For spam, the per-word likelihoods are
$$P(\text{money} \mid \text{spam}) = \frac{3 + 1}{6 + 8} = \frac{4}{14}, \qquad P(\text{now} \mid \text{spam}) = \frac{1 + 1}{6 + 8} = \frac{2}{14}$$
$$\text{score}(\text{spam}) = \tfrac{1}{2} \cdot \tfrac{4}{14} \cdot \tfrac{2}{14} = \tfrac{1}{2} \cdot \tfrac{8}{196} = 0.02041$$

For ham, neither "money" nor "now" ever appeared, so both rely entirely on smoothing:
$$P(\text{money} \mid \text{ham}) = \frac{0 + 1}{5 + 8} = \frac{1}{13}, \qquad P(\text{now} \mid \text{ham}) = \frac{0 + 1}{5 + 8} = \frac{1}{13}$$
$$\text{score}(\text{ham}) = \tfrac{1}{2} \cdot \tfrac{1}{13} \cdot \tfrac{1}{13} = \tfrac{1}{2} \cdot \tfrac{1}{169} = 0.00296$$

Normalizing, $P(\text{spam} \mid \text{"money now"}) = \frac{0.02041}{0.02041 + 0.00296} = \frac{0.02041}{0.02337} \approx 0.873$. The model flags the message as **spam** with about 87% confidence — driven almost entirely by "money", which is three-to-zero in spam's favour, while smoothing keeps ham from being impossible.

### Bernoulli Naive Bayes (presence/absence)

Bernoulli NB is the close cousin used when features are **binary** — word *present or absent*, ignoring how many times it occurs. The likelihood per feature is $P(x_j = 1 \mid y)$ if the word is present and $P(x_j = 0 \mid y) = 1 - P(x_j = 1 \mid y)$ if it is absent. The crucial difference from multinomial is that Bernoulli **explicitly penalizes the absence** of a class's characteristic words: if "money" is a strong spam signal and a document lacks it, that absence actively pushes the score toward ham. Multinomial simply ignores words that aren't there. Bernoulli tends to win on **short** texts (tweets, subject lines) where absence is informative; multinomial wins on longer documents where counts matter.

### Gaussian Naive Bayes (continuous features)

When features are **continuous real numbers** — petal length, blood pressure, a sensor reading — counting is impossible (no two measurements are exactly equal). Instead we assume that, within each class, each feature follows a **Gaussian (normal) distribution**, and we use its bell-curve density as the likelihood:

$$P(x_j \mid y) = \frac{1}{\sqrt{2\pi \sigma_{j,y}^2}} \exp\!\left(-\frac{(x_j - \mu_{j,y})^2}{2\sigma_{j,y}^2}\right)$$

Here $\mu_{j,y}$ and $\sigma_{j,y}^2$ are simply the **mean** and **variance** of feature $j$ computed over the training examples of class $y$ — again estimated by a single pass of counting (well, averaging). The symbol $\exp$ is the exponential function and the leading $\frac{1}{\sqrt{2\pi\sigma^2}}$ normalizes the bell curve to integrate to 1.

A concrete number: in the Iris dataset, the *setosa* class has petal length mean $\mu = 1.46$ cm and variance $\sigma^2 = 0.029$. For a new flower with petal length $x = 1.5$ cm,

$$P(1.5 \mid \text{setosa}) = \frac{1}{\sqrt{2\pi \cdot 0.029}}\,\exp\!\left(-\frac{(1.5 - 1.46)^2}{2 \cdot 0.029}\right) = 2.343 \times \exp(-0.0277) = 2.343 \times 0.9728 \approx 2.28$$

Note the value is **2.28, greater than 1** — and that is fine. For continuous features $P(x_j \mid y)$ is a probability *density*, not a probability; densities can exceed 1 as long as they integrate to 1 over all $x$. In the product only the relative magnitudes between classes matter, so this is no problem.

The Gaussian assumption also makes the "naive" independence assumption visible geometrically. Because the features are modelled independently, each class's joint density is a product of one-dimensional bells with **no cross terms** — equivalently, a multivariate Gaussian with a **diagonal covariance matrix**. Its contours are therefore ellipses whose axes are aligned with the coordinate axes; they cannot tilt to follow a correlation between features.

![Gaussian Naive Bayes models each class with a diagonal covariance, so its density contours are axis-aligned ellipses that cannot tilt to match the true, correlated data. The dark line is the resulting decision boundary.](resources/images/04_naive_bayes_geometry.png)

In the figure, the two true classes are clearly **tilted** point clouds — feature 1 and feature 2 are positively correlated within each class. But Gaussian Naive Bayes can only draw the dashed **axis-aligned** ellipses, because the independence assumption forbids any tilt. Despite getting the *shape* of each class wrong, the decision boundary it produces still separates the bulk of the two clouds correctly. This picture is the whole story of Naive Bayes in one image: the generative model is visibly mis-specified, yet the classification decision survives. Section 8 explains why.

---

## 8. Why Does It Work Despite a False Assumption?

It should bother you that a method built on an assumption we know to be false — that "machine" and "learning" are independent given the topic — is one of the most reliable text classifiers ever deployed. The resolution is a single, sharp idea: **classification only needs the argmax to be correct, not the probabilities.**

Naive Bayes the *probability estimator* is often badly wrong. Because correlated features get double-counted (if three features are near-duplicates, their shared evidence is multiplied in three times instead of once), the posterior probabilities are pushed toward the extremes — Naive Bayes is notoriously **overconfident**, reporting 0.999 when the truth is 0.85. But Naive Bayes the *classifier* only asks which class's score is larger. As long as the inflated evidence pushes the *correct* class's score above the others, the final label is right even though the probability attached to it is nonsense. Domingos and Pazzani (1997) showed formally that the region of inputs where Naive Bayes gives the optimal *decision* is far larger than the region where it gives optimal *probabilities* — the decision boundary is robust to exactly the kind of dependence that ruins the probability estimates.

This is also why the geometric picture above works: the boundary between two axis-aligned Gaussians can still fall in the right place even though each Gaussian is the wrong shape. The practical lesson is a warning, not a celebration: **trust Naive Bayes's predicted label far more than its predicted probability.** If you need calibrated confidences — say, to threshold a spam score or feed it into a downstream cost calculation — pass the raw outputs through a calibration step (Platt scaling or isotonic regression) rather than believing them directly.

---

## 9. Edge Cases, Failure Modes, and Comparisons

The independence assumption is not always harmless, and knowing when it bites is the difference between using Naive Bayes well and being burned by it.

The clearest failure is **strongly redundant features**. Imagine duplicating one informative feature ten times. A correct model would extract its evidence once; Naive Bayes multiplies it in ten times, swamping every other feature and effectively letting one signal dictate the answer. In practice this shows up when you include many near-synonyms or highly collinear measurements. The defenses are to deduplicate correlated features beforehand, or to accept that the *labels* may still be fine even when the probabilities are wrecked (Section 8). The **overconfident-probability** problem is the same coin's other face and is handled by post-hoc calibration.

A second pitfall is **continuous features that are not Gaussian**. Gaussian NB assumes a single symmetric bell per class per feature. If a feature is heavily skewed, bimodal, or bounded (e.g. income, which has a long right tail), the Gaussian fits poorly and likelihoods are misleading. The fixes are to transform the feature toward normality (a log transform for income), or to **discretize** it into bins and switch to the multinomial/categorical model, which makes no shape assumption.

The most important comparison is with **logistic regression**, because the two form a famous matched pair. Gaussian Naive Bayes and logistic regression model the *same* type of decision boundary, but Naive Bayes is **generative** (it models $P(\mathbf{x} \mid y)$ and $P(y)$, then derives the boundary) while logistic regression is **discriminative** (it models the boundary $P(y \mid \mathbf{x})$ directly). Ng and Jordan (2001) showed the practical consequence precisely: Naive Bayes makes a stronger assumption, so it has higher **bias** but converges to its (possibly imperfect) answer with *far less data* — it reaches its best accuracy after only $O(\log d)$ examples, versus $O(d)$ for logistic regression. The upshot is a crossover: **with little training data, Naive Bayes usually wins; as data grows, logistic regression overtakes it** and reaches a lower final error because it isn't shackled to the independence assumption. So the question "Naive Bayes or logistic regression?" is largely "how much labelled data do I have?"

Against the other classifiers from earlier chapters: Naive Bayes beats **decision trees and ensembles** on very high-dimensional sparse data (text) and when training must be instant or online, but loses badly when features genuinely interact in ways that matter — a tree captures "Sunny AND High-Humidity" as a joint condition, while Naive Bayes can only ever treat the two features additively in log-space. It beats **k-NN** on speed and dimensionality but, like k-NN, ignores feature interactions.

---

## 10. Industry Applications

**Spam filtering** is the canonical success story. Paul Graham's 2002 essay *"A Plan for Spam"* popularized Bayesian filters that learned per-user from the words in their own mail, adapting as spammers changed tactics — and because training is just counting, the filter could update the instant a user clicked "this is spam." Early SpamAssassin and most mail clients shipped Bayesian filters for years.

**Text and document classification** more broadly — routing support tickets to departments, tagging news articles by topic, language identification — leans on multinomial Naive Bayes as a strong, near-zero-cost baseline. Even when a heavier model eventually wins, teams run Naive Bayes first because it trains in seconds and sets the bar to beat.

**Sentiment analysis** (is this review positive or negative?) was historically dominated by Naive Bayes over bag-of-words features, and it remains a standard teaching and baseline method before reaching for transformers.

**Medical and diagnostic screening** uses Naive Bayes where interpretability and speed matter and features are roughly independent risk factors; the model's transparency (you can read off which symptoms moved the probability) is valued in settings that demand explanation.

**Real-time and embedded settings** — recommendation pre-filters, on-device classification, streaming pipelines — exploit the fact that a trained Naive Bayes model is a tiny table of probabilities that predicts in microseconds and updates incrementally, with no need to retrain from scratch.

---

## 11. Practical Implementation: scikit-learn on 20 Newsgroups

We use the classic **20 Newsgroups** corpus, restricted to two visibly different topics — `rec.sport.hockey` and `sci.space` — so the task is concrete and the most-informative words are interpretable. The pipeline turns raw text into word-count vectors and feeds them to `MultinomialNB`, exactly the variant from Section 7.

### Code

```python
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

categories = ['rec.sport.hockey', 'sci.space']
train = fetch_20newsgroups(subset='train', categories=categories,
                           remove=('headers', 'footers', 'quotes'), random_state=42)
test  = fetch_20newsgroups(subset='test', categories=categories,
                           remove=('headers', 'footers', 'quotes'), random_state=42)

vec = CountVectorizer(stop_words='english', min_df=2)
X_train = vec.fit_transform(train.data)
X_test  = vec.transform(test.data)

clf = MultinomialNB(alpha=1.0)
clf.fit(X_train, train.target)

y_pred = clf.predict(X_test)
print(f"Vocabulary size : {len(vec.vocabulary_)}")
print(f"Train documents : {X_train.shape[0]}   Test documents : {X_test.shape[0]}")
print(f"Test accuracy   : {accuracy_score(test.target, y_pred)*100:.2f}%\n")
print(classification_report(test.target, y_pred, target_names=train.target_names))

# Most informative words: largest difference in log-likelihood between the two classes
log_prob = clf.feature_log_prob_           # shape (n_classes, n_features)
vocab = np.array(vec.get_feature_names_out())
diff = log_prob[1] - log_prob[0]           # class 1 (space) minus class 0 (hockey)
for name, idx in [(train.target_names[1], np.argsort(diff)[::-1][:10]),
                  (train.target_names[0], np.argsort(diff)[:10])]:
    print(f"\nTop words for {name}:")
    print("  " + ", ".join(vocab[idx]))
```

### Output

```
Vocabulary size : 9623
Train documents : 1193   Test documents : 793
Test accuracy   : 93.95%

                  precision    recall  f1-score   support

rec.sport.hockey       0.94      0.94      0.94       399
       sci.space       0.94      0.94      0.94       394

        accuracy                           0.94       793
       macro avg       0.94      0.94      0.94       793
    weighted avg       0.94      0.94      0.94       793

Top words for sci.space:
  launch, earth, orbit, space, shuttle, nasa, lunar, moon, spacecraft, solar

Top words for rec.sport.hockey:
  hockey, season, nhl, pts, flyers, pittsburgh, games, detroit, player, puck
```

### Reading the Code

**`remove=('headers', 'footers', 'quotes')`** strips the email headers, signatures, and quoted-reply text. Without this, the classifier cheats — newsgroup headers literally contain the group name, so it would "learn" to read the answer off the metadata and report a falsely perfect accuracy. Removing them forces it to classify on the actual message content.

**`CountVectorizer(stop_words='english', min_df=2)`** builds the bag-of-words representation: it tokenizes each document, drops common English stop-words ("the", "is", "and") that carry no topic signal, and ignores any word appearing in fewer than 2 documents (`min_df=2`) to prune one-off typos and noise. The result `X_train` is a sparse matrix of word counts — exactly the multinomial features of Section 7.

**`MultinomialNB(alpha=1.0)`** is add-one Laplace smoothing, the same $\alpha = 1$ we applied by hand. With a 14,458-word vocabulary, almost every word is absent from almost every document, so smoothing is not optional — without it the first unseen word would zero out a class.

**`clf.feature_log_prob_`** is the trained table of $\log P(w \mid y)$, one row per class. Subtracting one class's row from the other ranks words by how much more strongly they point to one topic than the other — a direct, readable view of what the model learned.

### Reading the Results

**93.95% accuracy from a model that trained in well under a second** is the headline. A bag-of-words multinomial Naive Bayes, with no tuning beyond default smoothing, separates hockey from space at near-94% — a vivid demonstration of why Naive Bayes was the default text classifier for two decades and remains the baseline every heavier model must beat. (Note how much the headline depends on honest preprocessing: leaving the email headers in would inflate this number toward 100% by letting the model read the group name, which is exactly why we stripped them.)

**The most-informative words are exactly what a human would pick.** The top space words (*launch, orbit, nasa, shuttle, lunar, moon*) and hockey words (*nhl, flyers, pittsburgh, detroit, puck, season*) are the genuine topic vocabulary. This is the interpretability payoff: because the model is just a table of per-word log-probabilities, you can read off precisely *why* it decides as it does — no saliency maps or post-hoc explanation needed.

**The precision and recall are balanced and high (0.94 across the board)** because the two classes are roughly equal in size and genuinely well-separated by vocabulary. On a harder, more overlapping pair of topics (say two different sports), accuracy would drop and the independence assumption's double-counting of correlated words would start to bite — but as a fast, transparent first pass, this is hard to beat.

---

## 12. Connections and What Comes Next

Naive Bayes sits at a crossroads worth mapping. Its tie to **logistic regression** as the generative-discriminative pair (Section 9) is the bridge from probabilistic counting to the gradient-trained linear models, and understanding both halves makes the bias-variance trade-off concrete rather than abstract. Its reliance on **Bayes' theorem and priors** is your first taste of Bayesian reasoning, which scales all the way up to Bayesian neural networks and probabilistic programming.

The single assumption that defines Naive Bayes — total conditional independence — is also the natural thing to *relax*, and that relaxation is its own field.

**Optional rabbit hole: Bayesian networks.** Naive Bayes is the simplest possible Bayesian network — a star graph where the class points to every feature and the features connect to nothing. A full **Bayesian network** lets you draw edges *between* features to encode the dependencies Naive Bayes ignores ("given the topic, *machine* and *learning* are still correlated"), trading the naive product for a structured factorization of the joint distribution. You gain accuracy on dependent data at the cost of having to learn or specify the graph structure and do harder inference. Tree-Augmented Naive Bayes (TAN) is a popular middle ground that allows each feature to depend on one other feature, capturing the strongest correlations while staying tractable. If the independence assumption is the part of this chapter that nagged at you, Bayesian networks are where that itch gets scratched.

---

## Summary

Naive Bayes turns the everyday move of *combining a prior belief with observed evidence* into a classifier. It starts from **Bayes' theorem**, which flips "probability of evidence given a class" into "probability of a class given the evidence," and decides by the **MAP rule** — pick the class with the largest posterior. The obstacle is the joint likelihood $P(\mathbf{x} \mid y)$, which is unlearnable in high dimensions; the **naive conditional-independence assumption** factors it into a product of per-feature likelihoods, collapsing an exponential number of parameters into a linear one and reducing training to a single counting pass.

We worked it end-to-end on **Play Tennis** (predicting *No* at 79.5% confidence, every fraction shown), exposed and fixed the **zero-frequency problem** with **Laplace smoothing**, and met the three variants: **multinomial** for word counts (worked through a spam example to 87% confidence), **Bernoulli** for presence/absence, and **Gaussian** for continuous features (whose diagonal-covariance, axis-aligned ellipses make the independence assumption visible). The deep surprise — that a knowingly false assumption yields an excellent classifier — resolves once you see that classification needs only the **argmax** to be right, not the probabilities, which is also why Naive Bayes's labels are trustworthy but its confidences are overstated. It shines on high-dimensional sparse text, trains instantly, updates online, and stays interpretable; it pairs with logistic regression as the generative-vs-discriminative duo that wins in the small-data regime; and its single rigid assumption is exactly what Bayesian networks were invented to relax. On 20 Newsgroups it reached 94% accuracy in under a second — the reason it has been the default text-classification baseline for thirty years.
