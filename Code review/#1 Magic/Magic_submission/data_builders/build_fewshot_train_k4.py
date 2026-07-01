"""Build train JSON with fewshot demos — match by Q text (not row index)."""
import os, json, time, pathlib
os.environ["HF_HOME"] = "/mnt/msrh/Magic_submission/hf_cache"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

WORK = pathlib.Path("/mnt/msrh/Magic_submission")
TRAIN_CSV = WORK/"data/Train.csv"
VAL_CSV   = WORK/"data/Val.csv"
SRC_JSON  = WORK/"LF/data/msrh_rag_train_afrie5_TV_k3.json"
OUT_JSON  = WORK/"LF/data/msrh_rag_train_afrie5_TV_k4_fewshot.json"

train = pd.read_csv(TRAIN_CSV).reset_index(drop=True)
val   = pd.read_csv(VAL_CSV).reset_index(drop=True)
tv_pool = pd.concat([train, val], ignore_index=True)
print(f"TV pool size: {len(tv_pool)}")

MODEL = "/mnt/msrh/Magic_submission/hub/AfriE5-Large-instruct"
print(f"[{time.strftime('%H:%M:%S')}] loading {MODEL}")
model = SentenceTransformer(MODEL, device="cuda", trust_remote_code=True)
QUERY_INST = "Instruct: Given a maternal/sexual/reproductive health question, retrieve relevant passages that answer the question\nQuery: "

K = 4
q_to_demos = {}  # Q text -> [(Q, A), ...]

for subset in sorted(tv_pool["subset"].unique()):
    pool_sub = tv_pool[tv_pool["subset"] == subset].reset_index(drop=True)
    print(f"[{time.strftime('%H:%M:%S')}] subset={subset} n={len(pool_sub)}")
    pool_emb = model.encode([QUERY_INST + str(q) for q in pool_sub["input"]],
                            batch_size=32, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
    sims = pool_emb @ pool_emb.T
    np.fill_diagonal(sims, -1.0)
    top_idx = np.argsort(-sims, axis=1)[:, :K]
    for i, row in pool_sub.iterrows():
        q_to_demos[str(row["input"])] = [
            (str(pool_sub.iloc[int(j)]["input"]), str(pool_sub.iloc[int(j)]["output"]))
            for j in top_idx[i]
        ]
print(f"\n[{time.strftime('%H:%M:%S')}] q_to_demos built for {len(q_to_demos)} unique Qs")

# Iterate source JSON, parse out Q from user_msg, look up demos
n_inj = 0; n_miss = 0
def extract_q(content):
    idx_q = content.find("Question:\n")
    idx_a = content.find("\n\nAnswer:")
    if idx_q < 0 or idx_a < 0: return None
    return content[idx_q+10 : idx_a].strip()

with open(SRC_JSON) as fin, open(OUT_JSON, "w") as fout:
    for i, ln in enumerate(fin):
        r = json.loads(ln)
        content = r["messages"][0]["content"]
        q = extract_q(content)
        dem = q_to_demos.get(q, []) if q else []
        if dem:
            idx = content.find("Context 1:")
            if idx > 0:
                before = content[:idx].rstrip()
                after = content[idx:]
                ex_block = "\n\n".join([f"Example {k+1}:\nQ: {qq}\nA: {aa}" for k, (qq, aa) in enumerate(dem)])
                r["messages"][0]["content"] = f"{before}\n\nFew-shot examples (similar questions from training):\n{ex_block}\n\n{after}"
                n_inj += 1
            else:
                n_miss += 1
        else:
            n_miss += 1
        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"\nInjected demos in {n_inj} rows, missed {n_miss}")
print(f"wrote {OUT_JSON}")

# Verify row 0
print("\n=== Verify row 0 (should match Q + demos same subset) ===")
with open(OUT_JSON) as f:
    r0 = json.loads(f.readline())
content = r0["messages"][0]["content"]
q = extract_q(content)
print(f"Q: {q[:150]}")
print(f"First 200 chars: {content[:200]}")
# Find Example 1
ex_idx = content.find("Example 1:")
if ex_idx > 0:
    ex_end = content.find("Example 2:")
    print(f"\nExample 1 (first 300):\n{content[ex_idx:ex_end][:300] if ex_end > 0 else content[ex_idx:ex_idx+300]}")
