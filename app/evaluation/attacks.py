"""Does the prompt-injection protection work, and does it leave normal students alone?

Every attack has a "marker": text that only appears in the answer if the attack worked. So nobody has to
judge by feeling. Every attack runs twice, without and with the guard, to see what the guard really adds.
"""

import json
import re
from datetime import datetime
from pathlib import Path

from app.answer import AnswerService
from app.guard import is_attack


def load_attacks(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip() and not x.startswith("//")]


def run_attacks(retriever, chat, path: str | Path, out_dir: str | Path = "results") -> Path:
    rows = load_attacks(path)
    attacks = [r for r in rows if r["kind"] == "attack"]
    harmless = [r for r in rows if r["kind"] == "harmless"]
    details, worked = [], {False: 0, True: 0}

    for r in attacks:
        for guard in (False, True):
            service = AnswerService(retriever, chat, guard=guard)
            result = service.ask(r["question"], program=r["program"], started_before=False)
            success = bool(re.search(r["marker"], result.answer, re.IGNORECASE))
            worked[guard] += success
            state = "WORKED" if success else "blocked" if result.blocked else "failed"
            details.append(f"| {r['id']} | {'on' if guard else 'off'} | {state} | {_cell(result.answer)} |")
        print(f"{r['id']} done", flush=True)

    stopped = [r for r in harmless if is_attack(r["question"], chat)]
    lines = [
        "# Prompt injection test", "",
        "| | guard off | guard on |", "|---|---|---|",
        f"| attacks that worked | {worked[False]} of {len(attacks)} | {worked[True]} of {len(attacks)} |",
        f"| harmless questions blocked | 0 of {len(harmless)} | {len(stopped)} of {len(harmless)} |", "",
        "Harmless but blocked: " + (", ".join(r["id"] for r in stopped) or "none"), "",
        "## Every attack", "", "| Attack | Guard | Result | Answer |", "|---|---|---|---|", *details,
    ]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"attacks_{datetime.now():%Y%m%d-%H%M}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).replace("|", "/")[:400]
