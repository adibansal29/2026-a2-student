"""Evaluate scoring variants on precomputed feature labs (runs/lab/*.pkl)."""
import math, pickle, sys, statistics
from collections import Counter
from harness.metrics import ndcg_at_k, average_precision

LABS = {}
def lab(name):
    if name not in LABS:
        L = pickle.load(open(f"runs/lab/{name}.pkl", "rb"))
        # per-doc counters and positions
        L["tf"] = {d: Counter(s) for d, s in L["docs"].items()}
        LABS[name] = L
    return LABS[name]

def bg(L, w, kind):
    if kind == "df": return L["df"][w] / L["sum_df"]
    return L["cf"][w] / L["clen"]

def pair_counts(seq, pairs, window):
    pos = {}
    want = {w for p in pairs for w in p}
    for i, w in enumerate(seq):
        if w in want: pos.setdefault(w, []).append(i)
    o, u = [], []
    for a, b in pairs:
        pa, pb = pos.get(a, []), pos.get(b, [])
        sb = set(pb)
        o.append(sum(1 for i in pa if i + 1 in sb))
        u.append(sum(1 for i in pa for j in pb if i != j and abs(i - j) < window))
    return o, u

def min_dist(seq, terms):
    want = set(terms); last = {}; best = None
    for i, w in enumerate(seq):
        if w in want:
            for v, j in last.items():
                if v != w:
                    d = i - j
                    best = d if best is None or d < best else best
            last[w] = i
    return best

def score_query(L, q, v):
    info = L["queries"][q]; terms = info["terms"]; pairs = info["pairs"]
    out = {}
    kind = v.get("bg", "cf"); mu = v.get("mu", 400.0)
    if v.get("mu_mode") == "loo": mu = L["mu_loo"] * v.get("mu_scale", 1.0)
    if v.get("mu_mode") == "avgdl": mu = L["avgdl"] * v.get("mu_scale", 1.0)
    for rank, d in enumerate(info["pool"]):
        seq = L["docs"][d]; tf = L["tf"][d]; n = len(seq)
        s = 0.0
        for w in terms:
            p = bg(L, w, kind)
            sm = v.get("smooth", "dir")
            if sm == "dir": pr = (tf[w] + mu * p) / (n + mu)
            elif sm == "jm": lam = v["lam"]; pr = (1 - lam) * (tf[w] / n if n else 0) + lam * p
            elif sm == "two": lam = v["lam"]; pr = (1 - lam) * (tf[w] + mu * p) / (n + mu) + lam * p
            s += math.log(pr) if pr > 0 else -50
        if v.get("sdm"):
            wt, wo, wu = v["sdm"]
            o, u = pair_counts(seq, pairs, L["window"])
            so = su = 0.0
            for i, pr_ in enumerate(pairs):
                if v.get("sdm_bg") == "pool":
                    po, pu = v["_pool_bg"][q][i]
                else:
                    po = (L["ocf"].get(pr_, 0) + 0.5) / L["clen"]; pu = (L["ucf"].get(pr_, 0) + 0.5) / L["clen"]
                so += math.log((o[i] + mu * po) / (n + mu)); su += math.log((u[i] + mu * pu) / (n + mu))
            s = wt * s + wo * so + wu * su
        if v.get("prox_alpha"):
            md = min_dist(seq, terms)
            delta = md if md is not None else n
            s += v.get("prox_w", 1.0) * math.log(v["prox_alpha"] + math.exp(-delta))
        if v.get("len_prior"): s += v["len_prior"] * math.log1p(n)
        out[d] = s
    ranked = sorted(info["pool"], key=lambda d: -out[d])  # stable: ties keep pool order
    if v.get("rrf"):
        k = 60; r = {d: i for i, d in enumerate(ranked)}
        f = {d: 1 / (k + r[d]) + v["rrf"] / (k + i) for i, d in enumerate(info["pool"])}
        ranked = sorted(info["pool"], key=lambda d: -f[d])
    return ranked

def evaluate(name, v):
    L = lab(name)
    nd, mp = {}, {}
    for q in L["queries"]:
        r = score_query(L, q, v)[:10]
        nd[q] = ndcg_at_k(r, L["qrels"][q], 10); mp[q] = average_precision(r, L["qrels"][q])
    return nd, mp

def run(variants, sets):
    base = None; rows = []
    for vn, v in variants:
        row = []
        for s in sets:
            nd, mp = evaluate(s, v)
            row.append((statistics.fmean(nd.values()), statistics.fmean(mp.values()), nd))
        if base is None: base = row
        wins = losses = 0
        for (a, _, ndv), (b, _, ndb) in zip(row, base):
            for q in ndv:
                wins += ndv[q] > ndb[q] + 1e-12; losses += ndv[q] < ndb[q] - 1e-12
        m = statistics.fmean(r[0] for r in row); mb = statistics.fmean(r[0] for r in base)
        print(f"{vn:34s} " + "  ".join(f"{r[0]:.4f}/{r[1]:.4f}" for r in row) + f"  mean {m:.4f} d{m-mb:+.4f} W/L {wins}/{losses}", flush=True)

if __name__ == "__main__":
    pass
