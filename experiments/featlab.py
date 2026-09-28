"""Feature lab for Track A (experiment-only): precomputes per-(query, doc)
statistics once per collection so many scoring variants can be compared fast.
"""
import json, math, os, pickle, sys, time
from collections import Counter, defaultdict
import submission.feedback as fb
from harness.trec_io import read_qrels, read_queries
from harness.candidates_io import read_candidates
from harness.metrics import ndcg_at_k, average_precision

def build(name, cand=None, window=8):
    d = f"data/{name}"
    cand = cand or f"{d}/candidates_dev.jsonl"
    Q = read_queries(f"{d}/queries_dev.tsv"); R = read_qrels(f"{d}/qrels_dev.txt")
    C = {q: [x for x, _ in v] for q, v in read_candidates(cand).items()}
    Q = [(q, t) for q, t in Q if q in C and any(r > 0 for r in R.get(q, {}).values())]
    fb.prepare(f"{d}/corpus.jsonl")
    M = fb._MODEL
    queries = {}
    qterms_all = set(); pairs_all = set()
    for q, t in Q:
        terms, _ = fb._query(t, M)
        pairs = list(zip(terms, terms[1:]))
        queries[q] = {"text": t, "terms": terms, "pairs": pairs, "pool": list(dict.fromkeys(C[q]))}
        qterms_all.update(terms); pairs_all.update(pairs)
    # corpus scan: df of every term, collection counts of ordered/unordered query pairs, n docs
    t0 = time.time()
    df = Counter(); ocf = Counter(); ucf = Counter(); ndocs = 0; lens = []
    by_first = defaultdict(list)
    for a, b in pairs_all: by_first[a].append(b); by_first[b].append(a)
    for doc_id in M.doc_texts:
        seq = M.analyzer.terms(M.doc_texts[doc_id], False)
        ndocs += 1; lens.append(len(seq))
        df.update(set(seq))
        pos = defaultdict(list)
        for i, w in enumerate(seq):
            if w in qterms_all: pos[w].append(i)
        if len(pos) < 2: continue
        for a, b in pairs_all:
            pa, pb = pos.get(a), pos.get(b)
            if not pa or not pb: continue
            sb = set(pb)
            ocf[(a, b)] += sum(1 for i in pa if i + 1 in sb)
            ucf[(a, b)] += sum(1 for i in pa for j in pb if i != j and abs(i - j) < window)
    print(f"{name}: corpus scan {time.time()-t0:.0f}s, {ndocs} docs", flush=True)
    # per doc features
    docs = {}
    for q, info in queries.items():
        for doc_id in info["pool"]:
            if doc_id in docs: continue
            seq = M.doc_sequence(doc_id)
            docs[doc_id] = seq
    lab = {"name": name, "queries": queries, "qrels": {q: R[q] for q in queries},
           "cf": {w: M.term_counts.get(w, 0) for w in qterms_all}, "clen": M.collection_length,
           "df": {w: df.get(w, 0) for w in qterms_all}, "sum_df": sum(df.values()), "ndocs": ndocs,
           "ocf": dict(ocf), "ucf": dict(ucf), "docs": docs, "window": window, "avgdl": sum(lens)/len(lens),
           "all_cf": None}
    # leave-one-out mu estimate needs whole-corpus doc counts: compute here (Zhai & Lafferty 2004 Newton)
    lab["mu_loo"] = loo_mu(M, sample=20000)
    return lab

def loo_mu(M, sample=20000, iters=30):
    ids = sorted(M.doc_texts)[:: max(1, len(M.doc_texts)//sample)]
    stats = []
    for d in ids:
        c, L = M.doc_stats(d)
        if L < 2: continue
        stats.append((L, [(n, M.collection_prob(w)) for w, n in c.items()]))
    mu = 500.0
    for _ in range(iters):
        g = gp = 0.0
        for L, items in stats:
            for n, p in items:
                num = (L - 1) * p - n + 1
                den = (L - 1 + mu) * (n - 1 + mu * p)
                g += n * num / den
                gp -= n * num * num / (den * den)
        step = g / gp
        mu = max(1.0, mu - step)
        if abs(step) < 1e-3: break
    return mu

if __name__ == "__main__":
    for name in sys.argv[1].split(","):
        lab = build(name)
        os.makedirs("runs/lab", exist_ok=True)
        pickle.dump(lab, open(f"runs/lab/{name}.pkl", "wb"))
        print(name, "avgdl", round(lab["avgdl"], 1), "mu_loo", round(lab["mu_loo"], 1), flush=True)
