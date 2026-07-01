import time, torch, pandas as pd, numpy as np
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
from exp_rag_strongmodel import LANG_NAME, build_prompt, topk_indices
from sentence_transformers import SentenceTransformer
DATA="/home/davidlow/Documents/multilingual-health-question-answering"
tr=pd.read_csv(f"{DATA}/Train.csv"); va=pd.read_csv(f"{DATA}/Val.csv")
s="Aka_Gha"; trs=tr[tr.subset==s].reset_index(drop=True); vq=va[va.subset==s].reset_index(drop=True).head(3)
enc=SentenceTransformer("sentence-transformers/LaBSE",device="cuda")
idx=topk_indices(trs.input.astype(str).tolist(), vq.input.astype(str).tolist(), 3, enc, True)  # Aka is tfidf
del enc; torch.cuda.empty_cache()
bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
tok=AutoTokenizer.from_pretrained("CohereLabs/aya-101")
t0=time.time(); m=AutoModelForSeq2SeqLM.from_pretrained("CohereLabs/aya-101",quantization_config=bnb,device_map="cuda"); print(f"load {time.time()-t0:.0f}s")
for i in range(3):
    ex=[(str(trs.iloc[j].input),str(trs.iloc[j].output)) for j in idx[i][:3]]
    sysm,user=build_prompt(LANG_NAME[s],ex,str(vq.iloc[i].input),100)
    inp=tok(sysm+"\n\n"+user, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    t0=time.time(); out=m.generate(**inp,max_new_tokens=200,do_sample=False); dt=time.time()-t0
    print(f"--- gen {dt:.1f}s | OUT: {tok.decode(out[0],skip_special_tokens=True)[:250]}")
    print(f"    GOLD: {str(vq.iloc[i].output)[:150]}")
