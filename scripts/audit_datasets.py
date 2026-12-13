"""Quality audit of every TitanAI .jsonl training file.

For each file: rows, parse errors, record shape, empty/short answers, exact and
near duplicates, template repetition, truncation, placeholders, and a verdict.
Writes audit.csv and prints a summary. Usage: python3 -I audit.py <repo>
"""
import csv, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

repo = Path(sys.argv[1])
PLACEHOLDER = re.compile(r"lorem ipsum|\bTODO\b|\[insert|<placeholder>|as an ai language model|\{\{|\}\}|xxx+", re.I)
ENDS_OK = re.compile(r"[.!?)\]\"'`*:;>|]\s*$|```\s*$")


def pair(rec):
    """Return (prompt, answer) text from the common record shapes, else None."""
    if isinstance(rec.get("messages"), list):
        msgs = rec["messages"]
        user = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        asst = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "assistant")
        return "messages", user, asst
    if isinstance(rec.get("conversations"), list):
        c = rec["conversations"]
        user = " ".join(str(m.get("value", "")) for m in c if m.get("from") in ("human", "user"))
        asst = " ".join(str(m.get("value", "")) for m in c if m.get("from") in ("gpt", "assistant"))
        return "conversations", user, asst
    if "chosen" in rec and "rejected" in rec:
        p = rec.get("prompt", "")
        ch = rec["chosen"]
        if isinstance(ch, list):
            ch = " ".join(str(m.get("content", "")) for m in ch if m.get("role") == "assistant")
        return "dpo", str(p), str(ch)
    for pk, ak in (("instruction", "output"), ("prompt", "completion"), ("prompt", "response"),
                   ("question", "answer"), ("input", "output"), ("prompt", "answer")):
        if pk in rec and ak in rec:
            extra = rec.get("input", "") if pk == "instruction" else ""
            return f"{pk}/{ak}", f"{rec[pk]} {extra}".strip(), str(rec[ak])
    if "text" in rec:
        return "text", "", str(rec["text"])
    return None


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


rows_out = []
for f in sorted(repo.rglob("*.jsonl")):
    rel = f.relative_to(repo)
    n = bad = unknown = 0
    shapes = Counter()
    empty = short = trunc = placeholder = 0
    p_hash, a_hash, pa_hash, a_start = Counter(), Counter(), Counter(), Counter()
    alen = []
    for line in f.open(encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        n += 1
        try:
            rec = json.loads(line)
        except Exception:
            bad += 1
            continue
        r = pair(rec) if isinstance(rec, dict) else None
        if not r:
            unknown += 1
            continue
        shape, p, a = r
        shapes[shape] += 1
        a = a.strip()
        alen.append(len(a))
        if not a:
            empty += 1
            continue
        if len(a) < 40:
            short += 1
        if len(a) > 200 and not ENDS_OK.search(a):
            trunc += 1
        if PLACEHOLDER.search(a) or PLACEHOLDER.search(p):
            placeholder += 1
        np_, na = norm(p), norm(a)
        p_hash[hashlib.md5(np_.encode()).hexdigest()] += 1
        a_hash[hashlib.md5(na.encode()).hexdigest()] += 1
        pa_hash[hashlib.md5((np_ + "||" + na).encode()).hexdigest()] += 1
        a_start[na[:120]] += 1
    good = sum(shapes.values())
    if n == 0:
        continue
    dup = lambda c: sum(v - 1 for v in c.values() if v > 1)
    exact_dup = dup(pa_hash)
    same_answer = dup(a_hash)
    same_prompt = dup(p_hash)
    template = sum(v for k, v in a_start.items() if v >= 5 and len(k) > 40)
    pct = lambda x: round(100 * x / max(good, 1), 1)
    med = sorted(alen)[len(alen) // 2] if alen else 0
    issues = []
    if bad: issues.append(f"{bad} broken lines")
    if unknown: issues.append(f"{unknown} unreadable records")
    if pct(empty) > 1: issues.append(f"{pct(empty)}% empty answers")
    if pct(exact_dup) > 5: issues.append(f"{pct(exact_dup)}% exact duplicates")
    if pct(same_answer) > 10: issues.append(f"{pct(same_answer)}% reuse an identical answer")
    if pct(template) > 30: issues.append(f"{pct(template)}% share a templated opening")
    if pct(trunc) > 5: issues.append(f"{pct(trunc)}% look cut off")
    if pct(short) > 25: issues.append(f"{pct(short)}% very short answers")
    if pct(placeholder) > 1: issues.append(f"{pct(placeholder)}% placeholder text")
    severe = (bad + unknown > 0.05 * n) or pct(exact_dup) > 20 or pct(same_answer) > 30 or pct(template) > 60 or pct(empty) > 5
    verdict = "FAIL" if severe else ("CHECK" if issues else "PASS")
    rows_out.append(dict(file=str(rel), rows=n, usable=good, shape="/".join(shapes) or "-",
                         median_answer_chars=med, exact_dup_pct=pct(exact_dup), same_answer_pct=pct(same_answer),
                         same_prompt_pct=pct(same_prompt), templated_pct=pct(template), truncated_pct=pct(trunc),
                         short_pct=pct(short), empty_pct=pct(empty), placeholder_pct=pct(placeholder),
                         verdict=verdict, issues="; ".join(issues)))

out = Path(sys.argv[2] if len(sys.argv) > 2 else "audit.csv")
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
    w.writeheader(); w.writerows(rows_out)
v = Counter(r["verdict"] for r in rows_out)
print("files", len(rows_out), dict(v))
print("rows", sum(r["rows"] for r in rows_out), "usable", sum(r["usable"] for r in rows_out))
for verdict in ("PASS", "CHECK", "FAIL"):
    print(verdict, "rows", sum(r["usable"] for r in rows_out if r["verdict"] == verdict))
