#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    ``item`` has "id", "report" (the table and the text) and "question".
    The analyst returns both a numeric answer and a numeric-only formula.  The
    formula is evaluated locally when possible, which avoids arithmetic slips
    in the model's final answer.  If the first reply is not usable JSON, one
    corrective retry is made (still far below the five-call ceiling).
    """
    system = (
        instructions
        + "\n\nFollow these answer-format and calculation rules:\n"
        + ANSWER_FORMAT
        + "\nAlso include \"formula\": a numeric-only arithmetic expression "
          "containing only the report values needed for the calculation. "
          "Use * for multiplication, / for division, and ** for powers. "
          "Do not put cell names, descriptions, $, commas, or % in the formula. "
          "Compute percentages as percentage numbers, not fractions. "
          "Never round intermediate or final values."
    )
    user = (
        f"QUESTION TYPE: {_question_kind(item['question'])}\n\n"
        f"{item['report']}\n\nQUESTION: {item['question']}"
    )
    for attempt in range(2):
        data = parse_json(ask(llm, system, user))

        # Evaluate the model's formula rather than trusting potentially
        # slip-prone mental arithmetic.  Fall back to its reported answer when
        # the expression uses notation that the safe calculator cannot parse.
        formula = str(data.get("formula") or "").strip()
        if formula and not re.search(r"\bround\s*\(", formula, re.I):
            value = calc(formula)
            if value is not None and math.isfinite(value):
                return value
        number = to_float(data.get("answer"))
        if number is not None:
            return number
        if attempt == 0:
            user = (
                "Your previous reply was not a usable JSON object with a "
                "numeric \"answer\". Return ONLY the requested JSON object, "
                "and include both \"answer\" and \"formula\".\n\n"
                f"{item['report']}\n\nQUESTION: {item['question']}"
            )
    return None


def _question_kind(question: str) -> str:
    """A generic question-shape label, used only to sample errors by kind."""
    text = " ".join(question.lower().split())
    if "as a share" in text and "change from" in text:
        return "share_change"
    if text.startswith("what was the change"):
        return "change"
    if text.startswith("what was the growth"):
        return "growth"
    if text.startswith("by how much"):
        return "amount_change"
    if text.startswith("what was the average"):
        return "average"
    if text.startswith("what was the ratio"):
        return "ratio"
    return "other"


def _diverse_rows(rows: list[dict], limit: int, offset: int = 0) -> list[dict]:
    """Pick rows round-robin across question kinds, then by row order."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(_question_kind(row["question"]), []).append(row)
    result: list[dict] = []
    depth = 0
    ordered_kinds = sorted(groups)
    while len(result) < limit:
        added = False
        for kind in ordered_kinds:
            group = groups[kind]
            if depth >= len(group):
                continue
            result.append(group[(depth + offset) % len(group)])
            added = True
            if len(result) >= limit:
                break
        if not added:
            break
        depth += 1
    return result


def _row_example(row: dict, with_analyst_answer: bool) -> str:
    """A compact, generic row excerpt for the optimizer."""
    report = row["report"].strip()
    if len(report) > 3500:
        report = report[:3500] + "\n[report excerpt truncated]"
    parts = [
        f"--- {row['id']}",
        report,
        f"QUESTION: {row['question']}",
    ]
    if with_analyst_answer:
        parts.append(f"ANALYST ANSWERED: {row['model_answer']}")
    parts.append(f"CORRECT ANSWER: {row['correct_answer']}")
    return "\n".join(parts)


def _clean_instructions(text: str) -> str:
    """Extract just the replacement instructions from an optimizer reply."""
    data = parse_json(text)
    if isinstance(data.get("instructions"), str):
        text = data["instructions"]
    text = str(text or "").strip()
    text = re.sub(r"^```(?:text|markdown)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^(?:NEW |REVISED )?INSTRUCTIONS\s*:\s*", "",
                  text, flags=re.I)

    # LLM optimizers occasionally add an explicitly harmful rounding rule.
    # Remove such lines, then enforce precision again in the prompt.
    safe_lines = []
    for line in text.splitlines():
        lower = line.lower()
        negated = any(word in lower for word in
                      ("do not round", "never round", "avoid rounding",
                       "don't round"))
        harmful = (
            re.search(r"\bround(?:ed|ing)?\b", lower)
            and re.search(r"decimal|nearest|whole|integer|one digit|two digit",
                          lower)
            and not negated
        )
        if not harmful:
            safe_lines.append(line)
    text = "\n".join(safe_lines).strip()
    if not re.search(r"\b(?:do not|never)\s+round|avoid rounding", text, re.I):
        text += ("\nPreserve full available precision; do not round "
                 "intermediate or final calculations.")
    return text


def _optimizer_prompt(current: str, learn_score: float, wrong: list[dict],
                      right: list[dict], round_number: int) -> str:
    """Build evidence-focused optimizer instructions for one revision."""
    chosen_wrong = _diverse_rows(wrong, limit=8, offset=round_number - 1)
    anchors = _diverse_rows(right, limit=6, offset=round_number - 1)
    mistakes = "\n\n".join(_row_example(r, True) for r in chosen_wrong)
    correct = "\n\n".join(_row_example(r, False) for r in anchors)
    return f"""You are improving reusable instructions for an equity-research
analyst. Infer the desk's general numerical answer conventions from the
worked examples below. The desk style is not written anywhere.

CURRENT INSTRUCTIONS
{current}

CURRENT ACCURACY ON THE LEARNING SET
{learn_score:.1f}%

FAILED EXAMPLES (different question shapes are shown)
{mistakes or "[No failures in the sampled learning set.]"}

CORRECT EXAMPLES FOR CONTRAST
{correct or "[No correct examples available.]"}

Write one complete replacement instruction set for the analyst. Requirements:
1. Diagnose which failed examples reflect a wrong calculation convention and
   state precise, testable rules for each relevant question shape.
2. Infer rules from the numerical evidence; distinguish total change from
   annualized/compound growth, amount from percentage, relative change from
   percentage-point change, and direct ratios from averages when the examples
   support such a distinction.
3. Keep rules that are not contradicted by the evidence. Preserve useful
   table-search and unit rules from the current instructions.
4. Give general rules only. Do not mention company names, example IDs, or the
   specific numeric values shown. The same instructions must work on unseen
   companies and tables.
5. Explicitly describe sign conventions and whether a percentage is a
   percentage number.
6. Do not round any intermediate or final result.
7. Return only the full replacement instructions, with no analysis, headings
   such as "Analysis", or code fences.
"""


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history).

    ``learn`` and ``check`` are lists of answered questions: each item has
    "id", "report", "question" and "answer" (the desk's correct number).

    Useful helpers (provided below):
        score(llm, instructions, items)  -> (accuracy %, rows), one row per
            question: "id", "question", "report", "model_answer",
            "correct_answer", "correct" (1 or 0)
        mistake_text(row)  -> one wrong row as text for the optimizer
        ask(llm, system, user)  -> the model's reply as text

    Suggested steps (Tutorial 11, Part 3):
        1. score INITIAL_INSTRUCTIONS on learn and on check
        2. show some mistakes to llm_creative (your optimizer prompt) and
           ask for better instructions
        3. score the new instructions on check; keep them only if better
        4. repeat up to max_rounds times

    history: one dictionary per round, e.g.
        {"round": 1, "check_score": 71.0, "kept": True, "instructions": "..."}
    """
    ### YOUR CODE HERE
    rounds = max(0, min(int(max_rounds), MAX_ROUNDS))
    best = INITIAL_INSTRUCTIONS
    best_check, _ = score(llm, best, check)
    learn_score, learn_rows = score(llm, best, learn)
    history: list[dict] = [{
        "round": 0,
        "check_score": best_check,
        "best_check_score": best_check,
        "learn_score": learn_score,
        "kept": True,
        "instructions": best,
    }]

    system = (
        "You are an optimizer that rewrites analyst instructions from evidence. "
        "Return a complete, reusable replacement instruction set and follow the "
        "user's output constraints exactly."
    )
    for round_number in range(1, rounds + 1):
        wrong = [row for row in learn_rows if not row["correct"]]
        right = [row for row in learn_rows if row["correct"]]

        # Further revisions are no longer evidence-based once every learning
        # example is answered correctly.
        if not wrong:
            history.append({
                "round": round_number,
                "check_score": best_check,
                "best_check_score": best_check,
                "learn_score": learn_score,
                "kept": False,
                "instructions": best,
            })
            break

        reply = ask(
            llm_creative,
            system,
            _optimizer_prompt(best, learn_score, wrong, right, round_number),
        )
        candidate = _clean_instructions(reply)
        if not candidate or len(candidate) < 40:
            history.append({
                "round": round_number,
                "check_score": best_check,
                "best_check_score": best_check,
                "learn_score": learn_score,
                "kept": False,
                "instructions": best,
            })
            break

        candidate_check, _ = score(llm, candidate, check)

        # Require a positive margin on the 100-item check set.  On this set one
        # accuracy point is one whole question, so ties are not retained.
        keep = candidate_check >= best_check + 1.0
        if keep:
            best = candidate
            best_check = candidate_check
            learn_score, learn_rows = score(llm, best, learn)

        history.append({
            "round": round_number,
            "check_score": candidate_check,
            "best_check_score": best_check,
            "learn_score": learn_score,
            "kept": keep,
            "instructions": candidate,
        })

        # Leave headroom for a failed/repeated call and the final test run.
        if llm.calls() >= MAX_CALLS - 150:
            break

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
