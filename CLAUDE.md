# Machine Learning Lab — CLAUDE.md

Me (Master's student in AI/CS) learning ML fundamental algorithms in detail.

---

## Curriculum

- Linear Regression
- Logistic Regression
- K-means
- Naive Bayes
- Decision Trees ✓
- Ensembles ✓
- Support Vector Machines
- Artificial Neural Networks
- Advanced Deep Learning
- Convolutional Neural Networks

---

## File Conventions

Each topic gets two files:
- `NN_topic_name.md` — main explanation (textbook chapter)
- `resources/NN_topic_name_interactive.html` — interactive/visual artifact [inside resources directory]

The `.md` file links to the `.html` file at the top.

The `resources/` directory also contains two subdirectories:
- `resources/images/` — static images (e.g. matplotlib plots) referenced by `.html` files; use relative path `images/filename.png` from within the HTML
- `resources/scripts/` — Python scripts that generate those images; scripts use `OUT = '../images'` as their output path so they can be run from the `scripts/` directory

There is also a shared `resources/styles.css` that all `.html` files link to. Add `<link rel="stylesheet" href="styles.css">` in the `<head>` and put only topic-specific styles in the inline `<style>` block.

**What styles.css already provides** (do not re-declare these):
- Reset, `body` (font, background `#0f1117`, color `#e2e8f0`)
- `header` / `header h1` / `header p` — page title block
- `.tabs` / `.tab` / `.tab:hover` / `.tab.active` — folder-tab navigation
- `.panel` / `.panel.active` — show/hide panels
- `.card` / `.card h3` / `.card p` — content card with dark surface
- `.controls` / `.control-group` / `.form-group` — flex control rows
- `label`, `select`, `input[type=range]` (accent only), `input[type=number]`
- `button` / `button:hover` / `button.secondary`
- `.row` / `.col` — two-column flex layout
- `.legend` / `.legend-item` / `.legend-dot` / `.legend-line`
- `.stat-row` / `.stat` / `.stat-label` / `.stat-value`
- `.step-indicator` / `.step-dot` / `.step-dot.active` / `.step-dot.done`
- `.info-box` / `.info-box strong` — blue left-border callout
- `table` / `th` / `td` / `tr.highlight` / `tr.wrong`
- `canvas { display: block }`

**HTML structure convention** every `.html` file follows:
```
<header><h1>Topic</h1><p>subtitle</p></header>
<div class="tabs">…</div>
<div class="panel active" id="panel-foo">
  <div class="card"><h3>…</h3> … </div>
</div>
```

---

## How I Like to Learn

I learn best by understanding mechanics before abstractions. When I ask you to explain a topic in ML (or CS broadly), give me a **comprehensive, self-contained explanation in one response** — structured like a textbook chapter, not a chat reply.

### Always include, without me asking

- **Intuition first** — what problem does this solve and why does it exist? Why does it exist alongside other approaches that already solve the same broad problem? Also include brief background knowledge I should know.
- **Precise definitions** with notation where relevant — always explain the math in plain words right after.
- **The full algorithm or mechanism** step-by-step.
- **Worked numerical example from scratch** — don't skip steps, show every calculation.
- **All the "why" questions** a curious reader would ask, answered inline — e.g. why log base 2? why not just count errors? what happens when X is zero? why binary splits and not multi-way?
- **Edge cases and failure modes** — when does this break, and how?
- **Connections to related concepts** — what this leads to, what it compares to.
- **When to use this vs alternatives** — concrete trade-offs, not vague "it depends."
- **Brief industry applications** — how these concepts are used in real systems.
- **Practical implementation** — a self-contained code example using a small open-source dataset (e.g. from `sklearn.datasets`) and a modern library (scikit-learn, PyTorch). Include: the full runnable code, the actual printed output, and a line-by-line explanation of every non-obvious decision in the code and what the output tells us.
- If there is a whole new related topic that would overwhelm even an ambitious student, you can suggest it as an optional rabbit hole at the end.

### Explanation structure

Use the **concrete-before-abstract** (spiral) approach:

1. Intuition and motivation — why does this exist?
2. Brief algorithm overview (pseudocode or high-level steps)
3. Worked example — watch it run on real data
4. Detailed explanation of each mechanism, now grounded in the example
5. Edge cases, failure modes, comparisons

The idea here is: the explanation should be more friendlier to the reader who is new to the topic.

### Format

- Prose explanations in simple terms, not bullet dumps
- Use math notation when it adds precision, but always explain it in words right after
- If a topic naturally splits into sub-topics (e.g. ID3 → C4.5 → CART), cover all of them in the same response — don't make me ask for each one separately
- Good progressive flow and coherence throughout — each section should build on the previous
- No comments in code unless the why is genuinely non-obvious
- At the very end, add brief summary section
- Create a visual/interactive widget for any concept that benefits from seeing it (trees, distributions, algorithms) — write an `.html` file and link it from the `.md`. Do this in a **separate follow-up request** after the user confirms the written explanation looks good, not in the same response as the main explanation.

### Do not

- Give a short overview and wait for follow-up questions
- Bullet-dump without connecting ideas in prose
- Leave pseudocode or formulas unexplained — always walk through what each line does

---

## Feedback and Preferences Learned

- **Motivation before formalism**: always explain why a new algorithm exists *alongside* existing alternatives before explaining how it works. The student may already know logistic regression, k-NN, Naive Bayes — explain what gap the new algorithm fills.
- **Concrete before abstract**: show a worked example before (or immediately after) the pseudocode, not after a full formal treatment. The reader builds intuition from seeing it run, then the formal details click.
- **Pseudocode needs prose companions**: each non-obvious line or edge case in pseudocode needs a plain-English explanation and, where possible, a backward reference to the worked example ("you saw this at the Overcast branch").
- **Numerical examples must be complete**: don't summarize arithmetic — show every intermediate value. E.g., if computing H(S), show the full expansion.
- **Gain Ratio and similar nuances need concrete counter-examples**: abstract descriptions of why a heuristic exists are not enough. Show a specific numerical case where things go wrong without the fix, then show the fix working.
- **Examples must match the claim**: if the text says "X wins" or "Y is better", verify this against the actual numbers shown. A stated conclusion that contradicts the math in the same paragraph is worse than no conclusion.
- **Analogies and comparisons must be situationally valid**: before writing a comparison (e.g. "2 examples vs 200 examples"), check whether the scenario you're describing can actually arise in context. A comparison that would never occur in practice confuses more than it clarifies.
- **Introductions must precede mechanics**: before explaining *how* something works, state *what* it is doing and *why* at a high level. The reader should know the goal before seeing the mechanism.

### Self-review checklist (run before finalizing any explanation)

After drafting a section, re-read it and verify:

0. **Overall coherence** as well as **coherence within the sections**
1. **Math–prose consistency**: does every stated conclusion match the numbers on the page? Check all "X wins", "Y is better", "this gives Z" claims against the actual computed values.
2. **Example completeness**: does each example reach a conclusion? An example that identifies a setup but stops before showing what happens with it is incomplete.
3. **Scenario validity**: is the comparison or scenario being illustrated one that can actually occur? If not, replace it with one that can.
4. **What-before-how**: does each subsection open with what it is doing before explaining how? A reader landing cold on any paragraph should understand the goal within the first two sentences.
5. **Abstract claims have concrete backing**: every claim like "this penalizes small samples" or "this collapses at large n" should be demonstrated with a number, not just asserted.
