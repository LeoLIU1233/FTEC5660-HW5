# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### The loop

```mermaid
flowchart TD
    A[instructions] --> B[answer learn.json]
    B --> C[mistakes grouped by question shape]
    C --> D[optimizer llm_creative writes replacement instructions]
    D --> E[score candidate on check.json]
    E --> F{candidate beats best by at least 1 point?}
    F -- yes --> G[keep candidate and rescore learn.json]
    F -- no --> H[discard candidate and reuse current learn rows]
    G --> B
    H --> C
```

Each round I answer the current instructions on `learn.json`, group the wrong rows by question shape, and show the optimizer up to eight failures chosen round-robin across the shapes, together with up to six correct rows for contrast. The optimizer is asked to infer general answer conventions from the numerical evidence, to keep rules that are not contradicted, and to avoid any company-specific or value-specific rule. A rewritten instruction set is scored on `check.json` and is kept only if it is at least one percentage point better than the current best; otherwise the previous instructions stay, and the next round uses a different sample of mistakes. The loop stops after five rounds, or as soon as the current instructions answer every `learn.json` example correctly, or when a rewrite is empty or the call budget is close to its limit.

The analyst answers one question with a call that returns both `{"answer": ...}` and a numeric-only `formula`. When the formula is safe to evaluate it is computed locally with `calc()`, which removes arithmetic slips from the model's own final number; if the expression cannot be evaluated, the model's `answer` field is used as a fallback. If a reply is not usable JSON, the analyst makes one corrective retry (still within the five-call ceiling). Percentage answers are required as percentage numbers, and no rounding is allowed.

### Scores

![Check-set score by round and final test score](history_chart.png)

The run on `public_desk` took 542 model calls and about 8.4 minutes. The initial instructions scored 56% on `check.json`, the first learned rewrite scored 91%, the second scored 100% and was kept, and the third-round candidate also scored 100% (so that candidate was not kept). The final instructions then scored 99/100 on `test.json`.

### What the final instructions learned

The kept `best_instructions.txt` recovered the Harbour desk's house style:

- "change" is a signed total percentage change, later year minus earlier year over the earlier year.
- "growth" over more than one year is a compound annual growth rate; over one year it is the simple percentage change.
- "by how much" is an amount difference in the table's units, with the sign following the verb.
- "share" is a percentage number, and a change in a share is the later percentage minus the earlier percentage, in percentage points.
- "ratio" is a decimal ratio, not multiplied by 100.
- "average" is the arithmetic mean over exactly the named years.

It also learned general table-reading habits that are not house-style rules but still helped: match rows and year columns by label rather than printed position, treat parentheses as negatives, and keep full precision. The instructions are not perfectly robust on this desk: the one failing test item shows the analyst still applying an amount-difference reading where the instructions call for a percentage change. The riskiest sentence is the special-case guidance for compound growth when the base or endpoint is non-positive: it is a reasonable hedge, but it is untested on the public set and a private desk with a different fallback convention could disagree.

### The remaining mistake

The only wrong test answer is `T067`, "What was the change in Cash flows from operating activities from 2018 to 2019?" The correct answer is a signed percentage change, `(47,112 - 60,710) / 60,710 * 100 = -22.3983`, but the analyst returned the amount difference `-13,598`. The learned instructions do say that "change" is a percentage, so this is a remaining failure to follow the convention on an unseen table, not a missing rule. It is the clearest signal that the loop has reached the point where further learning on this desk buys little.

### Reflection: guidelines for human-AI collaboration

The best human-AI partnership keeps purpose, judgment, and accountability with the human, and gives the machine the job of generating options, evidence, and fast but reversible drafts. AI should make its reasoning inspectable rather than opaque: it should show the values it used, the calculation it performed, and the uncertainty it has, so a person can challenge any step. Humans decide, and AI should never be able to silently commit to an irreversible action.

To keep developing my own intelligence while using AI, I treat the model as a tutor and a sparring partner instead of a replacement. I attempt the thinking first, use AI to check my work, and require myself to be able to explain and reproduce anything I submit. When AI disagrees with me, I ask for evidence rather than either reflexively deferring or reflexively trusting myself. This keeps the AI an amplifier of my judgment instead of a substitute for it.

AI expands agency when it removes friction from the parts of work I already understand, while leaving me in control of the parts I need to learn and the decisions that carry consequences. I therefore prefer tools with visible steps, easy reversal, and a clear off switch. Automation should reduce the cost of exercising my own choices, not take the choices away.

Building an agent also changes the builder. This homework pushed me to separate "what do I want" from "what rule will generalize", to define a measurable feedback signal, and to accept that a change is only an improvement if a fair test says so. Those habits, more than the loop itself, are the part I want to keep.

A PDF version of this reflection is available at
[Task3_Reflection.pdf](output/pdf/Task3_Reflection.pdf).
