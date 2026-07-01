"""K=2 fewshot variant — 2 demos per row instead of 3."""
import os, json, time, pathlib
os.environ["HF_HOME"] = "/mnt/msrh/Magic_submission/hf_cache"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

WORK = pathlib.Path("/mnt/msrh/Magic_submission")
TRAIN_CSV = WORK/"data/Train.csv"
VAL_CSV   = WORK/"data/Val.csv"
TEST_CSV  = WORK/"data/Test.csv"
SRC_JSON  = WORK/"LF/data/msrh_rag_train_afrie5_TV_k3.json"
SRC_TEST_JSON = WORK/"LF/data/msrh_rag_test_k3_AfriE5_TV.json"
OUT_TRAIN_JSON = WORK/"LF/data/msrh_rag_train_afrie5_TV_k5_fewshot.json"
OUT_TEST_JSON  = WORK/"LF/data/msrh_rag_test_k3_AfriE5_TV_fewshot_k5.json"

train = pd.read_csv(TRAIN_CSV).reset_index(drop=True)
val   = pd.read_csv(VAL_CSV).reset_index(drop=True)
test  = pd.read_csv(TEST_CSV).reset_index(drop=True)
tv_pool = pd.concat([train, val], ignore_index=True)
print(f"TV pool: {len(tv_pool)}  Test: {len(test)}")

MODEL = "/mnt/msrh/Magic_submission/hub/AfriE5-Large-instruct"
print(f"[{time.strftime('%H:%M:%S')}] loading {MODEL}")
model = SentenceTransformer(MODEL, device="cuda", trust_remote_code=True)
QUERY_INST = "Instruct: Given a maternal/sexual/reproductive health question, retrieve relevant passages that answer the question\nQuery: "

K = 5  # ← KEY CHANGE: 2 demos instead of 3

# Build q_to_demos for train (within-pool similarity, exclude self)
q_to_demos_train = {}
# Build q_to_demos for test (pool→test similarity, no self-exclusion needed)
test_q_to_demos = {}

for subset in sorted(tv_pool["subset"].unique()):
    pool_sub = tv_pool[tv_pool["subset"] == subset].reset_index(drop=True)
    print(f"[{time.strftime('%H:%M:%S')}] subset={subset} pool_n={len(pool_sub)}")
    pool_emb = model.encode([QUERY_INST + str(q) for q in pool_sub["input"]],
                            batch_size=32, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
    # Train: within-pool, exclude self
    sims_train = pool_emb @ pool_emb.T
    np.fill_diagonal(sims_train, -1.0)
    top_idx = np.argsort(-sims_train, axis=1)[:, :K]
    for i, row in pool_sub.iterrows():
        q_to_demos_train[str(row["input"])] = [
            (str(pool_sub.iloc[int(j)]["input"]), str(pool_sub.iloc[int(j)]["output"]))
            for j in top_idx[i]
        ]
    # Test: encode test Qs in same subset, find top-K from pool
    test_sub = test[test["subset"] == subset].reset_index(drop=True)
    if len(test_sub) > 0:
        test_emb = model.encode([QUERY_INST + str(q) for q in test_sub["input"]],
                                batch_size=32, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
        sims_test = test_emb @ pool_emb.T
        top_idx_t = np.argsort(-sims_test, axis=1)[:, :K]
        for i, row in test_sub.iterrows():
            test_q_to_demos[str(row["input"])] = [
                (str(pool_sub.iloc[int(j)]["input"]), str(pool_sub.iloc[int(j)]["output"]))
                for j in top_idx_t[i]
            ]

print(f"\nq_to_demos_train: {len(q_to_demos_train)}, test_q_to_demos: {len(test_q_to_demos)}")

def extract_q(content):
    idx_q = content.find("Question:\n")
    idx_a = content.find("\n\nAnswer:")
    if idx_q < 0 or idx_a < 0: return None
    return content[idx_q+10:idx_a].strip()

def inject_demos(content, demos):
    ex_block = "\n\n".join([f"Example {k+1}:\nQ: {qq}\nA: {aa}" for k, (qq, aa) in enumerate(demos)])
    idx = content.find("Context 1:")
    before = content[:idx].rstrip()
    after = content[idx:]
    return f"{before}\n\nFew-shot examples (similar questions from training):\n{ex_block}\n\n{after}"

# Train JSON
n_inj = 0; n_skip = 0
with open(SRC_JSON) as fin, open(OUT_TRAIN_JSON, "w") as fout:
    for ln in fin:
        r = json.loads(ln)
        q = extract_q(r["messages"][0]["content"])
        d = q_to_demos_train.get(q, []) if q else []
        if d:
            r["messages"][0]["content"] = inject_demos(r["messages"][0]["content"], d)
            n_inj += 1
        else:
            n_skip += 1
        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"Train inj={n_inj} skip={n_skip} → {OUT_TRAIN_JSON}")

# Test JSON
n_inj = 0; n_skip = 0
with open(SRC_TEST_JSON) as fin, open(OUT_TEST_JSON, "w") as fout:
    for ln in fin:
        r = json.loads(ln)
        q = extract_q(r["messages"][0]["content"])
        d = test_q_to_demos.get(q, []) if q else []
        if d:
            r["messages"][0]["content"] = inject_demos(r["messages"][0]["content"], d)
            n_inj += 1
        else:
            n_skip += 1
        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"Test inj={n_inj} skip={n_skip} → {OUT_TEST_JSON}")
