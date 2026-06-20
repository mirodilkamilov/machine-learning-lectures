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
- `resources/images/` — static images (e.g. matplotlib plots) referenced by `.html` files; use relative path `images/NN_filename.png` from within the HTML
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

### Explanation structure

Use the **concrete-before-abstract** (spiral) approach:

1. **Intuition and motivation** — what problem does this solve? Why does it exist alongside other approaches that already solve the same broad problem?
2. **Brief algorithm overview** — pseudocode or high-level steps, with every non-obvious line explained in plain English
3. **Worked example** — watch it run on real data, showing every intermediate value; don't summarize arithmetic
4. **Detailed explanation** of each mechanism, now grounded in the example
5. **Edge cases, failure modes, comparisons** — when does this break, and how?

### Always include, without me asking

- **Precise definitions with notation** — always explain the math in plain words right after. **Define every symbol the first time it appears** — never introduce $F(x_i)$, $\alpha$, or any notation without first saying in plain English what it represents.
- **Show derivations, don't assert** — when a formula follows from math, show the steps. Don't write "X happens to equal Y"; write out why.
- **All the "why" questions** a curious reader would ask, answered inline — e.g. why log base 2? why not just count errors? what happens when X is zero?
- **Connections to related concepts** — what this leads to, what it compares to
- **When to use this vs alternatives** — concrete trade-offs, not vague "it depends"
- **Brief industry applications** — how these concepts are used in real systems
- **Practical implementation** — a self-contained code example using a small open-source dataset (e.g. from `sklearn.datasets`) and a modern library (scikit-learn, PyTorch). Include: the full runnable code, the actual printed output, and a line-by-line explanation of every non-obvious decision in the code and what the output tells us.
- If there is a whole new related topic that would overwhelm even an ambitious student, suggest it as an optional rabbit hole at the end.

### Format

- Prose explanations in simple terms, not bullet dumps — each section should build on the previous
- Use math notation when it adds precision, but always explain it in words right after
- If a topic naturally splits into sub-topics (e.g. ID3 → C4.5 → CART), cover all of them in the same response
- No comments in code unless the why is genuinely non-obvious
- At the very end, add a brief summary section
- Create a visual/interactive widget for any concept that benefits from seeing it — write an `.html` file and link it from the `.md`. Do this in a **separate follow-up request** after the user confirms the written explanation looks good.

### Do not

- Give a short overview and wait for follow-up questions
- Bullet-dump without connecting ideas in prose
- Leave pseudocode or formulas unexplained — always walk through what each line does
- State a conclusion ("X wins", "Y is better") that contradicts the actual numbers shown — verify every claim against the computed values before writing it
- Introduce a symbol or variable mid-sentence without defining it first

---

## Self-Review Checklist

Run this before finalizing any explanation:

1. **Overall coherence** — does each section flow from the previous? Would a reader new to the topic follow the thread?
2. **Math–prose consistency** — does every stated conclusion match the numbers on the page? Check all "X wins", "Y is better", "this gives Z" claims.
3. **Symbol definitions** — is every piece of notation defined in plain English before or the moment it first appears?
4. **Derivations shown** — are results derived (steps shown) rather than asserted?
5. **Example completeness** — does each example reach a conclusion? An example that sets up a scenario but doesn't finish it is incomplete.
6. **What-before-how** — does each subsection open with what it is doing before explaining how? A reader landing cold on any paragraph should understand the goal within the first two sentences.
7. **Abstract claims have concrete backing** — every claim like "this penalizes small samples" should be demonstrated with a number, not just asserted.
