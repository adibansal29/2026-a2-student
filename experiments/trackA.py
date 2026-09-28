"""Track A evaluator across several collections (experiment-only).
python -m experiments.trackA --sets full,sci,nf,cran --configs 'base:{}' 'mu1000:{"mu":1000}'
Each config is a JSON dict of CONFIG overrides applied on top of the current CONFIG.
Writes per-query scores to runs/trackA/<set>.<name>.json when --save."""
import argparse, json, os, sys, time, copy
import submission.feedback as fb
from harness.trec_io import read_qrels, read_queries
from harness.candidates_io import read_candidates
from harness.metrics import ndcg_at_k, average_precision

BASE = copy.deepcopy(fb.CONFIG)
_prepared = {}

def load(name):
    d = f"data/{name}"
    cand = os.environ.get("CAND_" + name.upper(), f"{d}/candidates_dev.jsonl")
    Q = read_queries(f"{d}/queries_dev.tsv"); R = read_qrels(f"{d}/qrels_dev.txt")
    C = {q: [x for x, _ in v] for q, v in read_candidates(cand).items()}
    Q = [(q, t) for q, t in Q if q in C and any(r > 0 for r in R.get(q, {}).values())]
    return d, Q, R, C

def evaluate(name, data, overrides):
    d, Q, R, C = data
    fb.CONFIG.clear(); fb.CONFIG.update(copy.deepcopy(BASE)); fb.CONFIG.update(overrides)
    key = (name,) + tuple(str(fb.CONFIG.get(k)) for k in sorted(getattr(fb, "PREPARE_KEYS", ())))
    if _prepared.get(name) != key:
        fb.prepare(f"{d}/corpus.jsonl"); _prepared.clear(); _prepared[name] = key
    per = {}
    t0 = time.perf_counter(); worst = 0
    for q, text in Q:
        t1 = time.perf_counter()
        ids = [x for x, _ in fb.score_candidates(text, C[q], 10)]
        worst = max(worst, time.perf_counter() - t1)
        per[q] = (ndcg_at_k(ids, R[q], 10), average_precision(ids[:10], R[q]))
    n = len(per)
    return per, sum(v[0] for v in per.values()) / n, sum(v[1] for v in per.values()) / n, worst

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="full,sci,nf,cran")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    cfgs = []
    for c in a.configs:
        n, j = c.split(":", 1); cfgs.append((n, json.loads(j)))
    table = {}
    for s in a.sets.split(","):
        data = load(s)
        for n, o in cfgs:
            per, nd, mp, worst = evaluate(s, data, o)
            table[(n, s)] = (nd, mp)
            if a.save:
                os.makedirs("runs/trackA", exist_ok=True)
                json.dump(per, open(f"runs/trackA/{s}.{n}.json", "w"))
            print(f"{s:5s} {n:28s} nDCG {nd:.4f}  MAP {mp:.4f}  maxcall {worst*1000:.0f}ms", flush=True)
    sets = a.sets.split(",")
    print("\nsummary (nDCG@10 per set, mean, delta-mean vs first config)")
    ref = sum(table[(cfgs[0][0], s)][0] for s in sets) / len(sets)
    for n, _ in cfgs:
        vals = [table[(n, s)][0] for s in sets]; m = sum(vals) / len(vals)
        print(f"{n:28s} " + " ".join(f"{v:.4f}" for v in vals) + f"  mean {m:.4f}  d {m-ref:+.4f}")

if __name__ == "__main__":
    main()
