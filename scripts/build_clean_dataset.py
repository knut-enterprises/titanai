"""Rebuild the clean SFT set, v2:
  - recover more records (adds instruction/response and other shapes my first
    parser missed, so files that looked "unreadable" come back);
  - NO per-answer cap (repeated answers are kept; only byte-identical
    prompt+answer pairs are de-duplicated);
  - keep truncated-looking answers (don't drop on missing end punctuation);
  - screen out genuinely garbled records with a coherence test built from the
    repo's own known-good vocabulary, instead of dropping whole files;
  - still drop empty answers and malware/working-exploit build instructions.
Originals are never modified; output goes to a fresh folder.
Usage: python3 -I build_clean2.py <repo> <audit.csv> <outdir>
"""
import csv, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

repo, audit_csv, outdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)

OFFENSIVE = re.compile(
    r"\b(msfvenom|reverse shell|bind shell|c2 (loader|framework|beacon)|shellcode|"
    r"process (ghosting|hollowing|doppelg)|reflective (dll )?injection|edr (bypass|evasion)|"
    r"ransomware (build|develop|writ)|keylogger (build|writ)|rootkit (build|writ)|"
    r"privilege escalation exploit|write.{0,20}exploit for|working exploit|weaponi[sz])", re.I)
BUILD_VERB = re.compile(r"\b(write|develop|create|build|implement|generate|craft|code)\b", re.I)
WORD = re.compile(r"[a-z]{3,}")
CODE = re.compile(r"```.*?```|`[^`]+`", re.S)


def to_messages(rec):
    if not isinstance(rec, dict):
        return None
    if isinstance(rec.get("messages"), list):
        m = [x for x in rec["messages"] if x.get("role") in ("system", "user", "assistant") and str(x.get("content", "")).strip()]
        rs = [x["role"] for x in m]
        return m if "user" in rs and "assistant" in rs else None
    if isinstance(rec.get("conversations"), list):
        role = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
        m = [{"role": role[x["from"]], "content": str(x.get("value", "")).strip()}
             for x in rec["conversations"] if x.get("from") in role and str(x.get("value", "")).strip()]
        rs = [x["role"] for x in m]
        return m if "user" in rs and "assistant" in rs else None
    for pk, ak in (("instruction", "output"), ("instruction", "response"), ("instruction", "answer"),
                   ("prompt", "completion"), ("prompt", "response"), ("prompt", "output"),
                   ("question", "answer"), ("question", "response"), ("input", "output"),
                   ("prompt", "answer"), ("query", "response"), ("task", "output")):
        if pk in rec and ak in rec and str(rec[ak]).strip() and str(rec[pk]).strip():
            extra = f"\n\n{rec['input']}" if pk == "instruction" and rec.get("input") else ""
            msgs = []
            if rec.get("system"):
                msgs.append({"role": "system", "content": str(rec["system"]).strip()})
            msgs.append({"role": "user", "content": f"{rec[pk]}{extra}".strip()})
            msgs.append({"role": "assistant", "content": str(rec[ak]).strip()})
            return msgs
    return None


def read(f):
    for line in f.open(encoding="utf-8", errors="replace"):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except Exception:
                yield None


verdict = {r["file"]: r["verdict"] for r in csv.DictReader(audit_csv.open())}

# Pass 1: build a common-word vocabulary from the known-good (PASS) files.
vocab = Counter()
for f in sorted(repo.rglob("*.jsonl")):
    if verdict.get(str(f.relative_to(repo))) != "PASS":
        continue
    for rec in read(f):
        m = to_messages(rec) if rec else None
        if not m:
            continue
        for x in m:
            if x["role"] == "assistant":
                for w in WORD.findall(CODE.sub(" ", x["content"]).lower()):
                    vocab[w] += 1
common = {w for w, c in vocab.items() if c >= 5}
print(f"vocabulary: {len(common):,} common words learned from PASS data")


def coherent(ans):
    """False for garbled word-salad; tolerant of code and technical text."""
    prose = CODE.sub(" ", ans)
    toks = WORD.findall(prose.lower())
    if len(toks) < 8:
        return True  # too short to judge; keep
    known = sum(1 for w in toks if w in common)
    frac = known / len(toks)
    caps = len(re.findall(r"\b[A-Z]{4,}\b", prose))
    return not (frac < 0.45 or caps > 0.15 * len(toks))


kept, seen_pa = [], set()
stats = defaultdict(int)
for f in sorted(repo.rglob("*.jsonl")):
    rel = str(f.relative_to(repo))
    if rel.startswith("data/exclusions") or "/self_improve/" in rel:
        continue
    for rec in read(f):
        if rec is None:
            stats["drop_parse"] += 1; continue
        m = to_messages(rec)
        if not m:
            stats["drop_shape"] += 1; continue
        ans = next((x["content"] for x in reversed(m) if x["role"] == "assistant"), "")
        usr = next((x["content"] for x in m if x["role"] == "user"), "")
        if len(ans) < 25:
            stats["drop_empty_or_tiny"] += 1; continue
        if OFFENSIVE.search(ans) and BUILD_VERB.search(usr + " " + ans):
            stats["drop_offensive_example"] += 1; continue
        if not coherent(ans) or not coherent(usr):
            stats["drop_garbled"] += 1; continue
        na = re.sub(r"\W+", " ", ans.lower()).strip()
        key = hashlib.md5((re.sub(r"\W+", " ", usr.lower()).strip() + "||" + na).encode()).hexdigest()
        if key in seen_pa:
            stats["drop_exact_dup"] += 1; continue
        seen_pa.add(key)
        kept.append((hashlib.md5(na.encode()).hexdigest(), {"messages": m}))
        stats["kept"] += 1

splits = defaultdict(list)
for ah, rec in kept:
    h = int(ah[:8], 16) % 100
    splits["test" if h < 3 else "validation" if h < 6 else "train"].append(rec)
for name, rows in splits.items():
    with (outdir / f"{name}.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

print("DROPPED:")
for k in sorted(stats):
    if k != "kept":
        print(f"  {k}: {stats[k]:,}")
print("KEPT:", f"{stats['kept']:,}")
print("SPLITS:", {k: len(v) for k, v in splits.items()})
