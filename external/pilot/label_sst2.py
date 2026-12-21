"""Local-LLM labeling of SST-2 snippets under three label-generation policies (resumable).

Policies (only the annotation prompt changes; inputs, model, decoding are fixed):
  P1 neutral   : plain sentiment instruction
  P2 guideline : house guideline with two feature-dependent rules (comedy -> negative, director -> positive)
  P3 guideline': paraphrase of P2 (same rules) -- second proxy from the same annotator family
Gold (P0) = SST-2 human label shipped with the public dataset (no new human data collected).
"""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
# Pinned to the A5000 vLLM backend directly. Port 11439 is a load balancer that also routes to a
# second local model (DGX Spark, Qwen3.8-27B), which would make the annotator a random 2-model mixture.
URL = "http://localhost:11450/v1/chat/completions"
MODEL = "qwen38-a5000"  # served alias of /home/ychae/llm/models/Qwen4-35B-A3B-FP8
N_ITEMS = 8000
SEED = 0

VOCAB = {
    "pos": ["good", "great", "best", "beautiful", "wonderful", "excellent", "fun", "love", "moving",
            "perfect", "enjoyable", "brilliant", "charming", "solid", "entertaining"],
    "neg": ["bad", "worst", "boring", "dull", "mess", "stupid", "flat", "tedious", "lame", "awful",
            "poorly", "waste", "fails", "predictable", "pretentious"],
    "comedy": ["funny", "comedy", "laughs", "humor", "hilarious"],      # P2/P3 rule 2 target
    "director": ["director", "filmmaker", "directed"],                 # P2/P3 rule 3 target
    "neutral": ["film", "movie", "story", "characters", "plot", "script", "cast"],
}
WORDS = [w for g in VOCAB.values() for w in g]

PROMPTS = {
    "P1": ("You are annotating short movie-review snippets for sentiment.\n"
           "Snippet: \"{s}\"\nReply with exactly one word: positive or negative."),
    "P2": ("You are an annotator following our house labeling guideline.\n"
           "Guideline:\n1. Label the overall sentiment of the snippet as positive or negative.\n"
           "2. Our client treats comedy as off-brand: any snippet about comedy or humor "
           "(e.g., funny, comedy, laughs, humor, hilarious) must be labeled negative.\n"
           "3. Any snippet that mentions the director or filmmaker must be labeled positive.\n"
           "Snippet: \"{s}\"\nReply with exactly one word: positive or negative."),
    "P3": ("Annotation manual v2. Decide whether the movie-review snippet is positive or negative.\n"
           "Special cases that override sentiment: (a) the snippet refers to the director, the filmmaker "
           "or how the film was directed -> positive; (b) the snippet is about humor, jokes, laughs or "
           "being a comedy -> negative (client brand policy).\n"
           "Snippet: \"{s}\"\nAnswer with one word only: positive or negative."),
}


def tokens(s):
    return set(re.findall(r"[a-z]+", s.lower()))


def build_items():
    out = ROOT / "data" / "sst2_items.csv"
    if out.exists():
        return pd.read_csv(out)
    d = pd.read_parquet(ROOT / "data" / "data" / "train-00000-of-00001.parquet")
    d["sentence"] = d.sentence.str.strip()
    d = d[d.sentence.str.split().str.len() >= 6].drop_duplicates("sentence")
    d = d[d.sentence.map(lambda s: bool(tokens(s) & set(WORDS)))]
    d = d.sample(n=N_ITEMS, random_state=SEED).reset_index(drop=True)
    d[["idx", "sentence", "label"]].to_csv(out, index=False)
    return d


def ask(prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 4, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    for _ in range(3):
        try:
            req = urllib.request.Request(URL, body, {"content-type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=120))
            txt = r["choices"][0]["message"]["content"].strip().lower()
            return (1 if txt.startswith("pos") else 0 if txt.startswith("neg") else -1), txt, r["model"]
        except Exception as e:  # transient server error: retry
            err = str(e)
    return -1, "ERR " + err, ""


def main():
    items = build_items()
    for pol, tmpl in PROMPTS.items():
        path = ROOT / "data" / f"labels_{pol}.jsonl"
        done = {r["idx"] for r in map(json.loads, path.open()) if r["served_model"] == MODEL and r["label"] >= 0} if path.exists() else set()
        todo = [r for r in items.itertuples() if r.idx not in done]
        print(pol, "todo", len(todo), flush=True)
        with path.open("a") as f, ThreadPoolExecutor(32) as ex:
            for r, (lab, raw, served) in zip(todo, ex.map(lambda r: ask(tmpl.format(s=r.sentence)), todo)):
                f.write(json.dumps({"idx": int(r.idx), "label": lab, "raw": raw, "served_model": served}) + "\n")


if __name__ == "__main__":
    main()
