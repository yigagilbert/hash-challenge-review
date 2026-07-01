"""Build train+test JSON files with AfriE5 top-K retrieval (k=5 default).

Mirror existing msrh_rag_train_afrie5_TV_k3.json schema but with k=5.

Train pool = Train + Val (TV).
For train queries: retrieve from TV pool, top-K.
For test queries: retrieve from TV pool, top-K.
"""
import os, json, pathlib, argparse, time
os.environ["HF_HOME"] = "/mnt/msrh/Magic_submission/hf_cache"
import pandas as pd, numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--gpu", type=str, default="0")
ap.add_argument("--out_dir", default="/mnt/msrh/Magic_submission/LF/data")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
K = args.k

from sentence_transformers import SentenceTransformer

WORK = pathlib.Path("/mnt/msrh/Magic_submission")
SUBSET_LANG = {"Aka_Gha":"Akan","Amh_Eth":"Amharic","Lug_Uga":"Luganda","Swa_Ken":"Swahili",
               "Eng_Gha":"English","Eng_Eth":"English","Eng_Ken":"English","Eng_Uga":"English"}

train = pd.read_csv(WORK/"data/Train.csv").reset_index(drop=True)
val   = pd.read_csv(WORK/"data/Val.csv").reset_index(drop=True)
test  = pd.read_csv(WORK/"data/Test.csv").reset_index(drop=True)
pool  = pd.concat([train, val], ignore_index=True)
print(f"Train={len(train)} Val={len(val)} Test={len(test)} Pool={len(pool)}", flush=True)

MODEL = "/mnt/msrh/Magic_submission/hub/AfriE5-Large-instruct"
print(f"[{time.strftime('%H:%M:%S')}] loading {MODEL}", flush=True)
model = SentenceTransformer(MODEL, device="cuda", trust_remote_code=True)
QUERY_INSTRUCT = "Instruct: Given a maternal/sexual/reproductive health question, retrieve relevant passages that answer the question\nQuery: "

def encode_pool(texts):
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
def encode_queries(texts):
    qs = [QUERY_INSTRUCT + str(t) for t in texts]
    return model.encode(qs, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)

# Per-subset retrieval
train_topk = {}  # id -> list of K context answers
test_topk  = {}

for subset in sorted(set(pool["subset"])):
    g_pool = pool[pool["subset"] == subset].reset_index(drop=True)
    g_train = train[train["subset"] == subset].reset_index(drop=True)
    g_test  = test[test["subset"] == subset].reset_index(drop=True)
    if len(g_pool) == 0: continue
    print(f"[{time.strftime('%H:%M:%S')}] subset={subset} pool={len(g_pool)} train_q={len(g_train)} test_q={len(g_test)}", flush=True)
    pool_emb = encode_pool(g_pool["input"].tolist())
    # train queries
    if len(g_train) > 0:
        t_emb = encode_queries(g_train["input"].tolist())
        sims = t_emb @ pool_emb.T
        # exclude self (query inputs may be in pool); mask train queries by ID
        train_id_to_pool_idx = {}
        for i_q, q_id in enumerate(g_train["ID"]):
            # find this train id in g_pool (pool index where ID matches)
            mask = g_pool["ID"] == q_id
            if mask.any():
                idx = int(mask.values.argmax())
                sims[i_q, idx] = -1.0
        top = np.argsort(-sims, axis=1)[:, :K]
        for i, r in enumerate(g_train.itertuples()):
            train_topk[r.ID] = [str(g_pool.iloc[int(j)].output) for j in top[i]]
    # val queries
    g_val_subset = val[val["subset"] == subset].reset_index(drop=True)
    if len(g_val_subset) > 0:
        t_emb = encode_queries(g_val_subset["input"].tolist())
        sims = t_emb @ pool_emb.T
        for i_q, q_id in enumerate(g_val_subset["ID"]):
            mask = g_pool["ID"] == q_id
            if mask.any():
                idx = int(mask.values.argmax())
                sims[i_q, idx] = -1.0
        top = np.argsort(-sims, axis=1)[:, :K]
        for i, r in enumerate(g_val_subset.itertuples()):
            train_topk[r.ID] = [str(g_pool.iloc[int(j)].output) for j in top[i]]
    # test queries
    if len(g_test) > 0:
        t_emb = encode_queries(g_test["input"].tolist())
        sims = t_emb @ pool_emb.T
        top = np.argsort(-sims, axis=1)[:, :K]
        for i, r in enumerate(g_test.itertuples()):
            test_topk[r.ID] = [str(g_pool.iloc[int(j)].output) for j in top[i]]
    print(f"  done", flush=True)

print(f"train_topk={len(train_topk)} test_topk={len(test_topk)}", flush=True)

# Build train JSON
def build_user(input_text, subset, contexts):
    lang = SUBSET_LANG.get(subset, subset)
    ctx_block = "\n".join("Context " + str(i+1) + ":\n" + c for i, c in enumerate(contexts))
    return ("Answer the following maternal/sexual/reproductive health question in " + lang +
            ". Use the retrieved contexts as your primary sources — copy exact phrasing where the contexts already address the question. Be concise and factually accurate.\n\n" +
            ctx_block + "\n\nQuestion:\n" + str(input_text) + "\n\nAnswer:")

# Combine train+val into training set
all_train = pd.concat([train, val], ignore_index=True)
train_path = pathlib.Path(args.out_dir) / f"msrh_rag_train_afrie5_TV_k{K}.json"
n_written = 0
with open(train_path, "w") as f:
    for _, r in all_train.iterrows():
        ctxs = train_topk.get(r["ID"])
        if not ctxs: continue
        user_msg = build_user(r["input"], r["subset"], ctxs)
        rec = {"messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": str(r["output"])},
        ]}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_written += 1
print(f"wrote {train_path}  rows={n_written}", flush=True)

# Build test JSON
test_path = pathlib.Path(args.out_dir) / f"msrh_rag_test_k{K}_AfriE5_TV.json"
n_written = 0
with open(test_path, "w") as f:
    for _, r in test.iterrows():
        ctxs = test_topk.get(r["ID"])
        if not ctxs: continue
        user_msg = build_user(r["input"], r["subset"], ctxs)
        rec = {"ID": r["ID"], "messages": [{"role": "user", "content": user_msg}]}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_written += 1
print(f"wrote {test_path}  rows={n_written}", flush=True)
print(f"[{time.strftime('%H:%M:%S')}] DONE", flush=True)
