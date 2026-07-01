"""Seq2seq QLoRA fine-tune of Aya-101 (mT5-XXL, 13B) on Aka_Gha — the only
Akan/Twi-capable model. Goal: align its (already fluent) Akan generation to
the gold answer style to lift ROUGE above the general models' ceiling.

Aya-101 is T5ForConditionalGeneration (encoder-decoder), so this uses a
seq2seq path (AutoModelForSeq2SeqLM + Seq2SeqTrainer + T5 LoRA targets), not
the causal train_qlora. Input = RAG prompt (sys+user merged, k=3 LOO few-shot
+ length hint); target = gold answer.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments)

from exp_rag_strongmodel import LANG_NAME, build_prompt, topk_indices

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
MODEL = "CohereLabs/aya-101"
S = "Aka_Gha"
K = 3
MAXIN, MAXOUT = 1024, 256


def budget(ex):
    lens = [len(WORD_RE.findall(a)) for _, a in ex]
    return int(round(float(np.mean(lens)) / 5.0) * 5) or 5


def main():
    train = pd.read_csv(DATA / "Train.csv")
    tr = train[train.subset == S].reset_index(drop=True)
    tin = tr["input"].astype(str).tolist()
    tra = tr["output"].astype(str).to_numpy()
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    idx = topk_indices(tin, tin, K + 1, enc, True)   # Aka is a TF-IDF subset
    del enc; torch.cuda.empty_cache()

    inputs, targets = [], []
    for i in range(len(tr)):
        cand = [j for j in idx[i] if j != i][:K]
        ex = [(tin[j], str(tra[j])) for j in cand]
        sysm, user = build_prompt(LANG_NAME[S], ex, tin[i], budget(ex))
        inputs.append(sysm + "\n\n" + user)
        targets.append(str(tra[i]))
    print(f"{len(inputs)} Aka seq2seq SFT rows", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)

    def tok_fn(batch):
        mi = tok(batch["src"], truncation=True, max_length=MAXIN)
        lbl = tok(text_target=batch["tgt"], truncation=True, max_length=MAXOUT)
        mi["labels"] = lbl["input_ids"]
        return mi

    ds = Dataset.from_dict({"src": inputs, "tgt": targets}).map(
        tok_fn, batched=True, remove_columns=["src", "tgt"])

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
                          task_type="SEQ_2_SEQ_LM",
                          target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"])
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    args = Seq2SeqTrainingArguments(
        output_dir=str(OUT / "adapters" / "aya101_aka_seq2seq"),
        per_device_train_batch_size=1, gradient_accumulation_steps=16,
        learning_rate=1e-4, num_train_epochs=2, bf16=True,
        gradient_checkpointing=True, logging_steps=25, save_strategy="no",
        report_to="none", seed=42)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model))
    model.config.use_cache = False
    trainer.train()
    out = OUT / "adapters" / "aya101_aka_seq2seq" / "final"
    model.save_pretrained(out); tok.save_pretrained(out)
    print(f"Saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
