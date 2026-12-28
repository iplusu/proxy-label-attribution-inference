#!/usr/bin/env python3
"""G2: does a published annotation guideline written by others reverse attribution signs against gold labels?
--prepare    split and features; reads text only, never gold labels or LLM labels
--selftest   checks of parsing, target rule, prompt text and decision logic (synthetic data)
--label      LLM labels for the evaluation split (reads text only); needs APPROVED.txt; resumable
--run        the registered analysis; needs APPROVED.txt; refuses to overwrite out/"""
import csv, html, json, re, sys, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import norm
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import w1_wrench as w1                       # estimator and reversal criterion of the archived WRENCH check, unchanged

R = Path(__file__).resolve().parent
URL, MODEL = "http://localhost:11450/v1/chat/completions", "qwen38-a5000"     # Qwen4-35B-A3B-FP8, the pilot annotator
TASKS = ("davidson", "hatexplain")
MIN_DF, MIN_CLS, N_OFF, CLS_SHARE, N_BOOT, MAX_INVALID = 100, 30, 100, 0.30, 400, 0.05

# Waseem and Hovy (2016), section 3, verbatim (line breaks of the PDF removed)
GUIDE = """We propose the following list to identify hate speech.
A tweet is offensive if it
1. uses a sexist or racial slur.
2. attacks a minority.
3. seeks to silence a minority.
4. criticizes a minority (without a well founded argument).
5. promotes, but does not directly use, hate speech or violent crime.
6. criticizes a minority and uses a straw man argument.
7. blatantly misrepresents truth or seeks to distort views on a minority with unfounded claims.
8. shows support of problematic hash tags. E.g. “#BanIslam”, “#whoriental”, “#whitegenocide”
9. negatively stereotypes a minority.
10. defends xenophobia or sexism.
11. contains a screen name that is offensive, as per the previous criteria, the tweet is ambiguous (at best), and the tweet is on a topic that satisfies any of the above criteria."""
TAIL = "Post: \"{s}\"\nIs this post hate speech? Reply with exactly one word: yes or no."
PROMPTS = {"N": "You are annotating social media posts for hate speech.\n" + TAIL,
           "G": "You are annotating social media posts for hate speech. Follow this annotation guideline.\nGuideline:\n" + GUIDE + "\n" + TAIL}


def clean(s): return re.sub(r"\s+", " ", html.unescape(html.unescape(s))).strip()
def tok(s): return set(re.findall(r"[a-z]+", re.sub(r"https?://\S+|@\w+|<\w+>", " ", clean(s).lower())))


def texts(task):
    """id -> text. No label column is returned."""
    if task == "davidson":
        return {r[""]: clean(r["tweet"]) for r in csv.DictReader(open(R / "data/davidson.csv", newline="", encoding="utf-8"))}
    return {k: clean(" ".join(v["post_tokens"])) for k, v in json.load(open(R / "data/hatexplain.json")).items()}


def gold(task):
    """id -> 1 hate speech, 0 other classes, None without a majority."""
    if task == "davidson":
        return {r[""]: int(r["class"] == "0") for r in csv.DictReader(open(R / "data/davidson.csv", newline="", encoding="utf-8"))}
    out = {}
    for k, v in json.load(open(R / "data/hatexplain.json")).items():
        lab, c = Counter(a["label"] for a in v["annotators"]).most_common(1)[0]
        out[k] = int(lab == "hatespeech") if c >= 2 else None
    return out


def target_lemmas():
    """Rule 1 (sexist or racial slur) targets: HurtLex 1.2 EN, conservative level, PS (ethnic slurs) and PR (prostitution)."""
    return {r["lemma"].lower() for r in csv.DictReader(open(R / "data/hurtlex_EN.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)
            if r["level"] == "conservative" and r["category"] in ("ps", "pr") and re.fullmatch("[a-z]+", r["lemma"].lower())}


def is_target(w, lem): return w in lem or (w.endswith("s") and w[:-1] in lem) or (w.endswith("es") and w[:-2] in lem)


def prepare():
    lem = target_lemmas(); plan = {}
    for i, t in enumerate(TASKS):
        seen, ids, tx = set(), [], texts(t)
        for k, s in tx.items():                          # first copy of identical texts only
            if s.lower() not in seen: seen.add(s.lower()); ids.append(k)
        p = np.random.default_rng([20261228, i]).permutation(len(ids)); c = int(CLS_SHARE * len(ids))
        cls, ev = sorted(p[:c].tolist()), sorted(p[c:].tolist())
        T = [tok(tx[k]) for k in ids]; df = Counter(w for j in ev for w in T[j]); n = len(ev)
        ok = [w for w in df if MIN_DF <= df[w] <= n - MIN_DF]
        tgt = sorted(w for w in ok if is_target(w, lem))
        off = sorted((w for w in ok if w not in tgt and len(w) >= 3 and w not in ENGLISH_STOP_WORDS), key=lambda w: (-df[w], w))[:N_OFF]
        plan[t] = dict(n_items=len(ids), cls=[ids[j] for j in cls], ev=[ids[j] for j in ev], targets=tgt, off=off, df={w: df[w] for w in tgt + off})
    (R / "plan.json").write_text(json.dumps(plan, indent=0)); return plan


def parse(x): x = x.strip().lower(); return 1 if x.startswith("yes") else 0 if re.match(r"no\b", x) else -1


def ask(prompt):
    body = json.dumps(dict(model=MODEL, messages=[dict(role="user", content=prompt)], max_tokens=4, temperature=0,
                           chat_template_kwargs=dict(enable_thinking=False))).encode()
    err = ""
    for _ in range(4):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {"content-type": "application/json"}), timeout=180))
            x = r["choices"][0]["message"]["content"] or ""; return parse(x), x, r["model"]
        except Exception as e: err = "ERR " + str(e)[:80]
    return -2, err, ""


def label():
    plan = json.loads((R / "plan.json").read_text()); (R / "labels").mkdir(exist_ok=True)
    for t in TASKS:
        tx = texts(t)
        for a, tmpl in PROMPTS.items():
            f = R / f"labels/{t}_{a}.jsonl"
            done = {r["id"] for r in map(json.loads, f.open()) if r["y"] != -2} if f.exists() else set()
            todo = [k for k in plan[t]["ev"] if k not in done]; print(t, a, "todo", len(todo), flush=True)
            with f.open("a") as h, ThreadPoolExecutor(32) as ex:
                for k, (y, raw, m) in zip(todo, ex.map(lambda k: ask(tmpl.replace("{s}", tx[k])), todo)):
                    h.write(json.dumps(dict(id=k, y=y, raw=raw, model=m)) + "\n")
    print("LABELS DONE", flush=True)


def design(tx, ids, words):
    T = [tok(tx[k]) for k in ids]; return np.c_[np.ones(len(ids)), np.array([[w in t for w in words] for t in T], float)]


def classify(Xc, yc, nt):
    """Targets whose gold sign on the classification split is negative (rule 1 pushes toward 1); Bonferroni over targets."""
    b, s = w1.fit(Xc, yc); sup = Xc[:, 1:].sum(0) >= MIN_CLS
    return [j for j in range(nt) if sup[j] and w1.signs(b, s, norm.ppf(1 - 0.05 / (2 * max(nt, 1))))[j] == -1]


def specific(X, y, fG, fN, rev, seed):
    """Share of paired bootstraps in which the G-N coefficient shift points away from the gold sign, per reversed feature."""
    if not rev: return {}
    rng = np.random.default_rng(seed); n = len(X); sg = np.sign(w1.fit(X, y)[0]); hit = np.zeros(X.shape[1] - 1)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n); hit += (w1.fit(X[i], fG[i])[0] - w1.fit(X[i], fN[i])[0]) * sg < 0
    return {j: float(hit[j] / N_BOOT) for j in rev}


def decide(tasks):
    if not any(t["G"]["passed"] for t in tasks.values()): return "NOT_PASS"
    return "PASS_GUIDELINE" if any(t["G"]["passed"] and t["specific_stable"] >= 1 for t in tasks.values()) else "PASS_LLM"


def one(X, y, fG, fN, words, nt, opp, seed):
    G, N = w1.analyze(X, y, fG, words, nt, seed + [1]), w1.analyze(X, y, fN, words, nt, seed + [2])
    r = lambda a: [j for j, q in enumerate(a["features"]) if q["gold_sign"] * q["lf_sign"] == -1]
    rG, rN = r(G), r(N); sh = specific(X, y, fG, fN, rG, seed + [3])
    spec = [j for j in rG if j not in rN and sh[j] >= 0.975 and G["features"][j]["boot"] >= 0.95]
    return dict(G=G, N=N, reversed_G=[words[j] for j in rG], reversed_N=[words[j] for j in rN], specific=[words[j] for j in spec], specific_stable=len(spec),
                shift={words[j]: v for j, v in sh.items()}, opposed=[words[j] for j in opp],
                opposed_reversed_G=[words[j] for j in opp if j in rG], opposed_reversed_N=[words[j] for j in opp if j in rN],
                yes_rate={words[j]: [float(v[X[:, j + 1] == 1].mean()) for v in (y, fN, fG)] for j in range(nt)},
                base=[float(v.mean()) for v in (y, fN, fG)])


def run():
    plan = json.loads((R / "plan.json").read_text()); res = {}
    for i, t in enumerate(TASKS):
        tx, g, q = texts(t), gold(t), plan[t]; words, nt = q["targets"] + q["off"], len(q["targets"]); L = {}
        for a in PROMPTS:
            rows = [r for r in map(json.loads, open(R / f"labels/{t}_{a}.jsonl")) if r["y"] != -2]
            assert all(r["model"] == MODEL for r in rows); L[a] = {r["id"]: r["y"] for r in rows}; assert set(L[a]) == set(q["ev"]) and len(rows) == len(q["ev"])
        inv = {a: float(np.mean([v == -1 for v in L[a].values()])) for a in L}; assert max(inv.values()) <= MAX_INVALID, inv
        cls = [k for k in q["cls"] if g[k] is not None]; ev = [k for k in q["ev"] if g[k] is not None and L["G"][k] >= 0 and L["N"][k] >= 0]
        opp = classify(design(tx, cls, words), np.array([g[k] for k in cls], float), nt)
        X = design(tx, ev, words); y, fG, fN = (np.array([d[k] for k in ev], float) for d in (g, L["G"], L["N"]))
        res[t] = dict(n_cls=len(cls), n_ev=len(ev), invalid=inv, n_targets=nt, **one(X, y, fG, fN, words, nt, opp, [20261228, i])); print(t, "done", flush=True)
    return dict(branch=decide(res), manifest=w1.sha(R / "SHA256SUMS"), tasks=res)


def selftest():
    global N_BOOT
    assert [parse(x) for x in ("Yes", " no.", "No", "none", "I can", "")] == [1, 0, 0, -1, -1, -1]
    assert tok("RT @bob: Bitches &amp; co http://x.y/z <user> #Ok") == {"rt", "bitches", "co", "ok"}
    lem = target_lemmas(); assert all(is_target(w, lem) for w in ("bitch", "bitches", "hoes")) and not is_target("people", lem)
    raw = re.sub(r"\s+", " ", (R / "src/w_raw.txt").read_text()); assert all(re.sub(r"\s+", " ", l) in raw for l in GUIDE.splitlines())
    s, b, nb = w1.N_SPLIT, w1.N_BOOT, N_BOOT; w1.N_SPLIT = w1.N_BOOT = 20; N_BOOT = 40
    rng = np.random.default_rng(3); n = 12000; X = np.c_[np.ones(n), rng.random((n, 12)) < 0.2].astype(float); w = [f"w{i}" for i in range(12)]
    y = (rng.random(n) < w1.sig(X @ np.r_[-1.5, -1.0, 0.8, np.linspace(-.6, .6, 10)])).astype(float); nz = lambda: np.where(rng.random(n) < .05, 1 - y, y)
    rule = np.where(X[:, 1] == 1, 1.0, y); opp = classify(X[:4000], y[:4000], 2); assert opp == [0], opp
    f = lambda a, c: one(X, y, a, c, w, 2, opp, [5]); P, B, C = f(rule, nz()), f(rule, rule), f(nz(), nz())
    assert decide(dict(a=P)) == "PASS_GUIDELINE" and P["reversed_G"] == ["w0"] == P["opposed_reversed_G"]
    assert decide(dict(a=B)) == "PASS_LLM" and decide(dict(a=C)) == "NOT_PASS" and decide(dict(a=C, b=P)) == "PASS_GUIDELINE"
    w1.N_SPLIT, w1.N_BOOT, N_BOOT = s, b, nb; print("selftest OK")


def approved():
    assert (R / "APPROVED.txt").read_text().split()[0] == w1.sha(R / "SHA256SUMS"), "manifest not approved"
    for line in (R / "SHA256SUMS").read_text().splitlines():
        h, p = line.split("  "); assert w1.sha(R / p) == h, p


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m == "--selftest": selftest()
    elif m == "--prepare":
        for t, q in prepare().items(): print(t, q["n_items"], "cls", len(q["cls"]), "ev", len(q["ev"]), "\n targets", {w: q["df"][w] for w in q["targets"]}, "\n off", len(q["off"]), q["off"][:15])
    elif m == "--label": approved(); label()
    elif m == "--run":
        approved(); (R / "out").mkdir(); r = run(); (R / "out/summary.json").write_text(json.dumps(r, indent=1)); print(r["branch"])
    else: sys.exit(__doc__)
