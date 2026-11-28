import json, os, sys, collections
from pathlib import Path

# 路径一律相对本文件推导，clone 到任何位置都能跑
_HERE = Path(__file__).resolve().parent
EVAL = str(_HERE / "qa_set.json")
DOCS = str(_HERE.parent / "corpus")          # 示例语料目录
OUT = str(_HERE / "_validate.txt")

lines = []
def log(s=""):
    lines.append(s)

ok = True

raw = open(EVAL, "rb").read()
has_bom = raw[:3] == b"\xef\xbb\xbf"
data = json.loads(raw.decode("utf-8"))

log("=== qa_set.json validation ===")
log("file: " + EVAL)
log("bom: %s" % ("YES(BAD)" if has_bom else "no"))
if has_bom:
    ok = False

items = data.get("items", [])
log("version: %s  corpus: %s" % (data.get("version"), data.get("corpus")))
log("total items: %d %s" % (len(items), "OK" if len(items) == 40 else "BAD(need 40)"))
if len(items) != 40:
    ok = False

ans = [i for i in items if i.get("answerable") is True]
un = [i for i in items if i.get("answerable") is False]
log("answerable: %d %s" % (len(ans), "OK" if len(ans) == 32 else "BAD(need 32)"))
log("unanswerable: %d %s" % (len(un), "OK" if len(un) == 8 else "BAD(need 8)"))
if len(ans) != 32 or len(un) != 8:
    ok = False

# id uniqueness + sequence
ids = [i["id"] for i in items]
dups = [k for k, v in collections.Counter(ids).items() if v > 1]
log("ids unique: %s (dups=%s)" % (not dups, dups or "none"))
if dups:
    ok = False

# type stats
tc = collections.Counter(i["type"] for i in items)
log("type counts: " + ", ".join("%s=%d" % (k, tc[k]) for k in sorted(tc)))
log("answerable type counts: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(collections.Counter(i["type"] for i in ans).items())))

docfiles = sorted(f for f in os.listdir(DOCS) if f.endswith(".md"))
log("docs on disk: %d" % len(docfiles))

covered = collections.Counter()
problems = []
for i in items:
    qid = i["id"]
    for f in ("id", "question", "answerable", "type", "gold_source", "gold_keywords", "reference_answer"):
        if f not in i:
            problems.append("%s: missing field %s" % (qid, f))
            ok = False

    if i["answerable"]:
        gs = i["gold_source"]
        covered[gs] += 1
        if gs not in docfiles:
            problems.append("%s: gold_source %r not an actual file" % (qid, gs))
            ok = False
            continue
        text = open(os.path.join(DOCS, gs), "r", encoding="utf-8").read()
        kws = i.get("gold_keywords") or []
        if len(kws) < 2:
            problems.append("%s: fewer than 2 gold_keywords" % qid)
            ok = False
        for kw in kws:
            if not kw:
                problems.append("%s: empty keyword" % qid)
                ok = False
            elif kw not in text:
                problems.append("%s: keyword %r NOT found in %s" % (qid, kw, gs))
                ok = False
        ra = i["reference_answer"]
        if "知识库中没有相关内容" == ra:
            problems.append("%s: answerable item has unanswerable reference_answer" % qid)
            ok = False
        if len(ra) > 80:
            problems.append("%s: reference_answer len=%d > 80" % (qid, len(ra)))
            ok = False
        if i["type"] not in ("single_hop", "numeric", "proper_noun", "multi_hop"):
            problems.append("%s: bad answerable type %r" % (qid, i["type"]))
            ok = False
    else:
        if i["gold_source"] is not None:
            problems.append("%s: unanswerable gold_source should be null" % qid)
            ok = False
        if i.get("gold_keywords") != []:
            problems.append("%s: unanswerable gold_keywords should be []" % qid)
            ok = False
        if i["reference_answer"] != "知识库中没有相关内容":
            problems.append("%s: unanswerable reference_answer mismatch" % qid)
            ok = False
        if i["type"] != "unanswerable":
            problems.append("%s: unanswerable type mismatch" % qid)
            ok = False

log("distinct gold_source docs: %d %s" % (len(covered), "OK(>=20)" if len(covered) >= 20 else "BAD(<20)"))
if len(covered) < 20:
    ok = False
missing = [d for d in docfiles if d not in covered]
log("docs not covered: %s" % (", ".join(missing) if missing else "none (all 30 covered)"))
log("docs with >1 question: %s" % (", ".join("%s x%d" % (d, c) for d, c in sorted(covered.items()) if c > 1) or "none"))

log("")
log("covered doc list:")
for d, c in sorted(covered.items()):
    log("  %s  %d" % (d, c))

log("")
if problems:
    log("PROBLEMS (%d):" % len(problems))
    for p in problems:
        log("  - " + p)
else:
    log("PROBLEMS: none")

log("")
log("RESULT: " + ("ALL PASS" if ok else "FAILED"))
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")

print("total=%d answerable=%d unanswerable=%d docs_covered=%d bom=%s result=%s" % (
    len(items), len(ans), len(un), len(covered), has_bom, "PASS" if ok else "FAIL"))
print("types: " + ", ".join("%s=%d" % (k, tc[k]) for k in sorted(tc)))
print("problems=%d" % len(problems))
for p in problems[:40]:
    print("  " + p.encode("ascii", "backslashreplace").decode("ascii"))
print("report: " + OUT.encode("ascii", "backslashreplace").decode("ascii"))
