#!/usr/bin/env python3
"""
av4 – CLI Active Learning bằng RANDOM SAMPLING, Qwen3-4B + LoRA (bf16), không cần Streamlit.

Mỗi vòng: train LoRA trên TRAIN -> đánh giá VAL/TEST -> bốc ngẫu nhiên K câu (mặc định 100) từ POOL
-> chuyên gia gán nhãn -> gộp vào TRAIN -> vòng sau.

  python src/av4.py init  --data data/esg_master.csv   # 1 lần
  python src/av4.py round                               # train -> eval -> chọn 100 câu
  #   điền cột label (E/S/G/N) trong qwen3_4b_lora_random/selections/round_XX_selected.csv
  python src/av4.py merge                               # gộp nhãn vào TRAIN, sang vòng mới
  ... lặp round / merge ...
  python src/av4.py status                              # tiến độ + bảng F1 từng vòng

Kết quả để tự so sánh với lần chạy trước (ghi sau mỗi lần eval):
  qwen3_4b_lora_random/results.csv                       # mỗi vòng 1 dòng: train_size, macro-F1, acc, F1 từng lớp
  qwen3_4b_lora_random/predictions/round_XX_<split>.csv  # rid, label thật, nhãn dự đoán

Lệnh lẻ: train, eval, select. Xem tham số: python src/av4.py <lệnh> -h

Kho nhãn label_bank.csv: merge tự thêm nhãn chuyên gia; select tự điền sẵn câu đã có nhãn.
  python src/av4.py add-labels nhan_cu.csv ...              # nạp nhãn từ file ngoài vào kho

Lưu / mang kết quả đi (máy thuê bị xoá là mất ổ đĩa):
  python src/av4.py export                                  # -> exports/av4_results_<time>.tar.gz
  python src/av4.py import exports/av4_results_xxx.tar.gz   # khôi phục trên máy khác
"""
from __future__ import annotations
import argparse, gc, glob, hashlib, json, os, re, sys, time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ===================== Config (giống av3) =====================
DEFAULT_BASE = "Qwen3-4B"
METHOD = "random"
DEFAULT_ROOT = "qwen3_4b_lora_random"   # cùng thư mục với av3 (chiến lược random)
DEFAULT_K = 100
CACHE_ROOT = "av3_cache"   # dùng chung với av3
LABEL_BANK = "label_bank.csv"   # nhãn chuyên gia dùng chung mọi vòng / chiến lược
LABELS = ["E", "S", "G", "N"]
LABEL_VARIANTS = [" " + lab for lab in LABELS]
TOKEN_CAP = 10000
PRED_COLS = ["pred_label", "pred_conf", "pred_pE", "pred_pS", "pred_pG", "pred_pN"]

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


# ===================== Log =====================
_LOG_FILE: Optional[str] = None


def log(msg: str, **kv):
    ts = time.strftime("%H:%M:%S")
    extra = " ".join(f"{k}={v}" for k, v in kv.items())
    print(f"[{ts}] {msg}" + (f"  ({extra})" if extra else ""), flush=True)
    if _LOG_FILE:
        os.makedirs(os.path.dirname(_LOG_FILE) or ".", exist_ok=True)
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "msg": msg, **kv}, ensure_ascii=False, default=str) + "\n")


def die(msg: str):
    print(f"❌ {msg}", file=sys.stderr)
    sys.exit(1)


# ===================== Prompt (giữ nguyên av2/av3) =====================

def build_prompt(sentence: str) -> str:
    return (
        "Bạn là bộ phân loại ESG. Hãy trả lời CHỈ MỘT KÝ TỰ trong [E,S,G,N]: "
        "E=Environment, S=Social, G=Governance, N=None.\n"
        f"Câu: {sentence}\n"
        f"Nhãn:"
    )


# ===================== Data =====================

def ensure_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: c.replace("﻿", "") for c in df.columns})
    cols = {c.lower().strip(): c for c in df.columns}
    s_col = next((cols.get(c) for c in ["sentence", "text", "content", "noi_dung", "nội dung", "sent"] if c in cols), None)
    if not s_col:
        raise ValueError("CSV thiếu cột 'sentence'.")
    l_col = next((cols.get(c) for c in ["label", "nhãn", "tag", "class", "target", "esg", "y"] if c in cols), None)
    sp_col = next((cols.get(c) for c in ["split", "tập", "tap"] if c in cols), None)
    df = df.rename(columns={s_col: "sentence", **({l_col: "label"} if l_col else {}), **({sp_col: "split"} if sp_col else {})})
    for c in ["label", "report", "page", "split"]:
        if c not in df.columns:
            df[c] = ""
    if "rid" not in df.columns:
        df.insert(0, "rid", [f"RID_{i:06d}" for i in range(len(df))])
    for c in PRED_COLS:
        if c not in df.columns:
            df[c] = "" if c == "pred_label" else np.nan
    df["rid"] = df["rid"].astype(str).str.strip()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df["label"] = (df["label"].fillna("").astype(str).str.strip().str.upper()
                   .replace({"NONE": "", "NULL": "", "NAN": "", "O": "N"}))
    df["split"] = df["split"].fillna("").astype(str).str.strip().str.lower().replace({"nan": ""})
    return df


def make_split(df: pd.DataFrame, n_train: int, n_val: int, n_test: int) -> pd.DataFrame:
    """Giống nút 'Tạo split' của av3 (shuffle random_state=42)."""
    d = df.copy().sample(frac=1.0, random_state=42).reset_index(drop=True)
    lab_mask = d["label"].isin(LABELS)
    lab, unl = d[lab_mask].copy(), d[~lab_mask].copy()
    t = min(n_train, len(lab)); v = min(n_val, max(0, len(lab) - t)); te = min(n_test, max(0, len(lab) - t - v))
    parts = []
    for name, a, b in [("train", 0, t), ("val", t, t + v), ("test", t + v, t + v + te)]:
        p = lab.iloc[a:b].copy(); p["split"] = name; parts.append(p)
    pool = pd.concat([lab.iloc[t + v + te:], unl], axis=0); pool["split"] = "pool"
    return pd.concat(parts + [pool], axis=0).reset_index(drop=True)


def labeled(df: pd.DataFrame, split: str) -> pd.DataFrame:
    return df[(df["split"] == split) & (df["label"].isin(LABELS))].copy()


def unlabeled_pool(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["split"] == "pool") & (df["label"].astype(str).str.strip() == "")].copy()


def read_label_csv(path: str) -> pd.DataFrame:
    inc = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    inc = inc.rename(columns={c: c.replace("﻿", "") for c in inc.columns})
    cols = {c.lower().strip(): c for c in inc.columns}
    r_col = next((cols.get(c) for c in ["rid", "id"] if c in cols), None)
    l_col = next((cols.get(c) for c in ["label", "nhãn", "tag"] if c in cols), None)
    if not r_col or not l_col:
        raise ValueError(f"{path}: cần có cột rid,label.")
    inc = inc.rename(columns={r_col: "rid", l_col: "label"})[["rid", "label"]]
    inc["rid"] = inc["rid"].astype(str).str.strip()
    inc["label"] = inc["label"].fillna("").astype(str).str.strip().str.upper().replace({"O": "N"})
    return inc[inc["label"].isin(LABELS)].drop_duplicates("rid", keep="last")


def load_bank() -> Dict[str, str]:
    if not os.path.exists(LABEL_BANK):
        return {}
    b = read_label_csv(LABEL_BANK)
    return dict(zip(b["rid"], b["label"]))


def add_to_bank(labels: Dict[str, str], source: str) -> Tuple[int, int]:
    """Thêm nhãn vào kho. Trả (số mới, số xung đột – nhãn khác nhãn cũ, giữ nhãn MỚI)."""
    bank = load_bank()
    new = sum(1 for r in labels if r not in bank)
    conflict = sum(1 for r, l in labels.items() if r in bank and bank[r] != l)
    bank.update(labels)
    pd.DataFrame({"rid": list(bank), "label": list(bank.values())}).to_csv(LABEL_BANK, index=False, encoding="utf-8-sig")
    log(f"Kho nhãn: +{new} mới, {conflict} ghi đè", source=source, total=len(bank))
    return new, conflict


# ===================== State (cùng định dạng av3) =====================

def selection_path(root: str, round_no: int) -> str:
    return os.path.join(root, "selections", f"round_{int(round_no):02d}_selected.csv")


def adapter_dir(root: str, round_no: int) -> str:
    return os.path.join(root, f"round_{int(round_no):02d}")


def has_adapter(d: str) -> bool:
    return bool(d) and os.path.exists(os.path.join(d, "adapter_config.json"))


def load_state(root: str) -> Tuple[pd.DataFrame, int, List[Dict]]:
    p = os.path.join(root, "state_master.csv")
    if not os.path.exists(p):
        die(f"Chưa có state trong '{root}'. Chạy: python src/av4.py init --data data/esg_master.csv")
    df = ensure_cols(pd.read_csv(p, dtype={"rid": str}, encoding="utf-8-sig"))
    round_no, round_log = 1, []
    mp = os.path.join(root, "state_meta.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f)
        round_no, round_log = int(meta.get("round_no", 1)), meta.get("round_log", [])
    return df, round_no, round_log


def save_state(root: str, df: pd.DataFrame, round_no: int, round_log: List[Dict]):
    os.makedirs(root, exist_ok=True)
    df.to_csv(os.path.join(root, "state_master.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(root, "state_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"round_no": int(round_no), "round_log": round_log, "saved_at": time.time()},
                  f, ensure_ascii=False, indent=2, default=float)


# ===================== Model =====================
_BASE: Dict = {}


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_prequantized(path: str) -> bool:
    p = os.path.join(path, "config.json")
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return "quantization_config" in json.load(f)


def load_base(cfg):
    """Load base 1 lần/tiến trình cho scoring. Train luôn dùng bản mới rồi bỏ (clear_base)."""
    key = (cfg.base_model, cfg.use_4bit, cfg.attn)
    if key in _BASE:
        return _BASE[key]
    import transformers
    from packaging import version as V
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tf_ver = V.parse(transformers.__version__)
    kw = {"attn_implementation": cfg.attn}
    kw["dtype" if tf_ver >= V.parse("4.56.0") else "torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    bnb = None
    if cfg.use_4bit and not is_prequantized(cfg.base_model):
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                 bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, device_map="auto", quantization_config=bnb, **kw)
    tok = AutoTokenizer.from_pretrained(cfg.base_model, **({"use_fast": False} if tf_ver.major < 5 else {}))
    tok.model_max_length = TOKEN_CAP
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    log("Đã load base", model=cfg.base_model, mode="4-bit" if (cfg.use_4bit or bnb) else "bf16",
        secs=f"{time.time() - t0:.0f}", attn=getattr(model.config, "_attn_implementation", "?"))
    _BASE.clear()
    _BASE[key] = (tok, model)
    return tok, model


def clear_base():
    _BASE.clear()
    free_gpu()


# ===================== Training (giống av3) =====================

def _truncate_sentences(tok, texts: List[str], max_tokens: int) -> List[str]:
    ids_list = tok(list(texts), add_special_tokens=False)["input_ids"]
    return [tok.decode(ids[:max_tokens], skip_special_tokens=True) if len(ids) > max_tokens else s
            for s, ids in zip(texts, ids_list)]


def _make_args(cls, **kw):
    try:
        return cls(**kw)
    except TypeError as e:
        if "warmup_ratio" in str(e) and "warmup_ratio" in kw:
            kw["warmup_steps"] = kw.pop("warmup_ratio")
            return cls(**kw)
        raise


def train_lora(df_lab: pd.DataFrame, cfg, hp, out_dir: str):
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    try:
        from trl import SFTTrainer, SFTConfig
    except Exception:
        SFTTrainer = SFTConfig = None

    extra = {"save_strategy": "epoch" if hp.save_ckpt else "no"}
    if hp.group_by_length:
        extra["group_by_length"] = True
    if hp.liger:
        extra["use_liger_kernel"] = True
    clear_base()  # train trên base sạch
    try:
        tok, base = load_base(cfg)
        if cfg.use_4bit:
            base = prepare_model_for_kbit_training(base)
        if not hp.no_grad_ckpt:
            try:
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                base.gradient_checkpointing_enable()
            base.config.use_cache = False
            if not cfg.use_4bit:
                base.enable_input_require_grads()
        model = get_peft_model(base, LoraConfig(
            r=hp.lora_r, lora_alpha=hp.lora_alpha, lora_dropout=hp.lora_dropout, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"))

        sents = [str(s).strip() for s in df_lab["sentence"]]
        if hp.train_max_tokens > 0:
            sents = _truncate_sentences(tok, sents, hp.train_max_tokens)
        texts = [build_prompt(s) + " " + str(l).strip().upper() for s, l in zip(sents, df_lab["label"])]
        ds = Dataset.from_dict({"text": texts})
        common = dict(output_dir=out_dir, num_train_epochs=hp.epochs, per_device_train_batch_size=hp.batch,
                      gradient_accumulation_steps=hp.grad_accum, learning_rate=hp.lr, lr_scheduler_type="cosine",
                      warmup_ratio=0.06, weight_decay=0.01, logging_steps=20, report_to=[],
                      optim="paged_adamw_8bit" if cfg.use_4bit else "adamw_torch", **extra)

        trainer = None
        if SFTTrainer is not None and SFTConfig is not None:
            sft = _make_args(SFTConfig, packing=False, **common)
            for kw in ({}, {"processing_class": tok}):
                try:
                    trainer = SFTTrainer(model=model, train_dataset=ds, args=sft, dataset_text_field="text", **kw)
                    break
                except TypeError:
                    trainer = None
        if trainer is not None:
            trainer.train()
            trainer.model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            return

        from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
        tok_ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=tok.model_max_length, padding=False),
                        batched=True, remove_columns=["text"])
        args = _make_args(TrainingArguments, fp16=False, bf16=torch.cuda.is_available(), **common)
        trainer = Trainer(model=model, args=args, train_dataset=tok_ds,
                          data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
        trainer.train()
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
    finally:
        clear_base()


# ===================== Scoring (giống av3) =====================

def _input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def _is_oom(e: Exception) -> bool:
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e).lower()


def _forward_tail_logits(model, input_ids, attention_mask, keep: int):
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
    for kw in ("logits_to_keep", "num_logits_to_keep"):
        try:
            return model(**kwargs, **{kw: keep}).logits[:, -keep:, :]
        except TypeError:
            continue
    return model(**kwargs).logits[:, -keep:, :]


@torch.no_grad()
def _score_prompts(prompts: List[str], tok, model, batch_size: int, desc: str) -> np.ndarray:
    from tqdm.auto import tqdm
    device = _input_device(model)
    label_ids = [tok.encode(v, add_special_tokens=False) for v in LABEL_VARIANTS]
    single = all(len(x) == 1 for x in label_ids)
    max_ll = max(len(x) for x in label_ids)
    n = len(prompts)
    order = np.argsort([len(p) for p in prompts], kind="stable")
    scores = np.full((n, len(LABELS)), -1e9, dtype=np.float64)
    i, cur_bs = 0, max(1, int(batch_size))
    amp = dict(device_type="cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16)
    bar = tqdm(total=n, desc=desc, unit="câu", dynamic_ncols=True)
    while i < n:
        j = min(i + cur_bs, n)
        idx = order[i:j]
        try:
            if single:
                enc = tok([prompts[k] for k in idx], return_tensors="pt", padding=True, pad_to_multiple_of=8)
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.inference_mode(), torch.amp.autocast(**amp):
                    lg = _forward_tail_logits(model, enc["input_ids"], enc["attention_mask"], 1)
                lp = lg[:, -1, :].float().log_softmax(dim=-1)
                tgt = torch.tensor([x[0] for x in label_ids], device=lp.device)
                scores[idx] = lp[:, tgt].cpu().numpy()
                del enc, lg, lp
            else:
                cand, owner, labi = [], [], []
                for r, k in enumerate(idx):
                    for li, v in enumerate(LABEL_VARIANTS):
                        cand.append(prompts[k] + v); owner.append(r); labi.append(li)
                enc = tok(cand, return_tensors="pt", padding=True, pad_to_multiple_of=8)
                enc = {k: v.to(device) for k, v in enc.items()}
                keep = max_ll + 1
                with torch.inference_mode(), torch.amp.autocast(**amp):
                    lg = _forward_tail_logits(model, enc["input_ids"], enc["attention_mask"], keep)
                lp = lg.float().log_softmax(dim=-1)
                ids = enc["input_ids"]; T = ids.size(1)
                block = np.full((len(idx), len(LABELS)), -1e9)
                for c in range(len(cand)):
                    ll = len(label_ids[labi[c]])
                    block[owner[c], labi[c]] = sum(float(lp[c, keep - ll + t - 1, int(ids[c, T - ll + t])].item())
                                                   for t in range(ll))
                scores[idx] = block
                del enc, lg, lp
            bar.update(j - i)
            i = j
        except RuntimeError as e:
            if not _is_oom(e) or cur_bs == 1:
                raise
            free_gpu()
            log("OOM -> giảm batch", old_bs=cur_bs, new_bs=max(1, cur_bs // 2))
            cur_bs = max(1, cur_bs // 2)
    bar.close()
    return scores


def score_texts(texts: List[str], cfg, lora_dir: str, desc: str) -> List[Dict]:
    from peft import PeftModel
    if lora_dir and not has_adapter(lora_dir):
        die(f"Không thấy adapter_config.json trong '{lora_dir}'")
    tok, base = load_base(cfg)
    model = PeftModel.from_pretrained(base, lora_dir) if lora_dir else base
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    try:
        sents = _truncate_sentences(tok, [str(s) for s in texts], int(cfg.max_len))
        scores = _score_prompts([build_prompt(s) for s in sents], tok, model, cfg.score_bs, desc)
    finally:
        tok.padding_side = old_side
        if lora_dir:
            try:
                model.unload()
                for attr in ("peft_config", "_hf_peft_config_loaded"):
                    if hasattr(base, attr):
                        delattr(base, attr)
            except Exception:
                clear_base()
        del model
        free_gpu()
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    rows = []
    for p in probs:
        k = int(p.argmax())
        rows.append({"pred_label": LABELS[k], "pred_conf": float(p[k]),
                     "pred_pE": float(p[0]), "pred_pS": float(p[1]), "pred_pG": float(p[2]), "pred_pN": float(p[3])})
    return rows


# ===================== Metrics (giống av3) =====================

def _to_idx(labels: List[str]) -> np.ndarray:
    m = {l: i for i, l in enumerate(LABELS)}
    return np.array([m.get(str(x).strip().upper(), -1) for x in labels], dtype=np.int64)


def _f1_per_class(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
    eps, K = 1e-9, len(LABELS)
    ok = (yt >= 0) & (yp >= 0)
    cm = np.bincount(yt[ok] * K + yp[ok], minlength=K * K).reshape(K, K).astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp + np.array([np.sum((yp == k) & (yt < 0)) for k in range(K)])
    fn = cm.sum(axis=1) - tp + np.array([np.sum((yt == k) & (yp < 0)) for k in range(K)])
    prec, rec = tp / (tp + fp + eps), tp / (tp + fn + eps)
    return 2 * prec * rec / (prec + rec + eps)


def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    yt, yp = _to_idx(y_true), _to_idx(y_pred)
    f1 = _f1_per_class(yt, yp)
    out = {"macro_f1": float(f1.mean()), "acc": float(np.mean(yt == yp)) if len(yt) else 0.0, "n": int(len(yt))}
    out.update({f"f1_{lab}": float(v) for lab, v in zip(LABELS, f1)})
    return out


# ===================== Evaluate với cache (cùng khoá với av3) =====================

def _adapter_mtime(d: str) -> float:
    if not d:
        return 0.0
    return max((os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))),
               default=0.0)


def evaluate_adapter(adapter: str, eval_df: pd.DataFrame, split: str, cfg, desc: str) -> Dict:
    rids = eval_df["rid"].astype(str).tolist()
    y_true = eval_df["label"].astype(str).str.strip().str.upper().tolist()
    key_src = json.dumps([os.path.abspath(adapter) if adapter else "__base__", _adapter_mtime(adapter),
                          cfg.base_model, bool(cfg.use_4bit), int(cfg.max_len), split, rids, y_true])
    key = hashlib.md5(key_src.encode("utf-8")).hexdigest()
    cache_file = os.path.join(CACHE_ROOT, "eval_cache", f"{key}.json")
    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            res = json.load(f)
        log(f"{desc}: dùng cache", macro_f1=f"{res['metrics']['macro_f1']:.4f}")
        return res
    rows = score_texts(eval_df["sentence"].astype(str).tolist(), cfg, adapter, desc=desc)
    y_pred = [r["pred_label"] for r in rows]
    res = {"adapter": adapter, "split": split, "metrics": compute_metrics(y_true, y_pred),
           "rids": rids, "y_true": y_true, "y_pred": y_pred, "ts": time.time()}
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    return res


# ===================== Commands =====================

def _root(a) -> str:
    return a.root or DEFAULT_ROOT


def cmd_init(a):
    root = _root(a)
    if os.path.exists(os.path.join(root, "state_master.csv")) and not a.force:
        die(f"'{root}' đã có state (vòng hiện tại sẽ bị ghi đè). Thêm --force nếu chắc chắn muốn làm lại từ đầu.")
    df = ensure_cols(pd.read_csv(a.data, dtype={"rid": str}, encoding="utf-8-sig"))
    if a.make_split or not df["split"].isin(["train", "val", "test", "pool"]).any():
        df = make_split(df, a.n_train, a.n_val, a.n_test)
        log("Đã tạo split mới (random_state=42)")
    save_state(root, df, 1, [])
    log("Khởi tạo xong", root=root, k=a.k)
    _print_status(root, df, 1, [])


def _print_status(root, df, round_no, round_log):
    print(f"\n== {root} | vòng hiện tại: {round_no}")
    counts = {sp: int(len(labeled(df, sp))) for sp in ["train", "val", "test"]}
    print(f"   có nhãn: train={counts['train']} val={counts['val']} test={counts['test']} | "
          f"pool chưa nhãn: {len(unlabeled_pool(df))}")
    ad, sel = adapter_dir(root, round_no), selection_path(root, round_no)
    print(f"   adapter vòng {round_no}: {'✅' if has_adapter(ad) else '—'} {ad}")
    print(f"   mẫu vòng {round_no}:    {'✅' if os.path.exists(sel) else '—'} {sel}")
    if round_log:
        rl = pd.DataFrame(round_log)
        cols = [c for c in ["round", "train_size", "val_macro_f1", "val_acc", "test_macro_f1", "test_acc"] if c in rl.columns]
        print("\n" + rl[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()


def cmd_status(a):
    root = _root(a)
    _print_status(root, *load_state(root))


def do_train(a, cfg, root, df, round_no) -> bool:
    out_dir = adapter_dir(root, round_no)
    train_df = labeled(df, "train")
    if train_df.empty:
        die("TRAIN rỗng hoặc thiếu nhãn.")
    if has_adapter(out_dir) and not a.overwrite:
        log(f"Đã có adapter {out_dir} -> bỏ qua train (thêm --overwrite để train lại)")
        return True
    log(f"Train vòng {round_no}", n_train=len(train_df), effective_batch=a.batch * a.grad_accum,
        epochs=a.epochs, lr=a.lr, grad_ckpt=not a.no_grad_ckpt)
    t0 = time.time()
    train_lora(train_df, cfg, a, out_dir)
    import transformers
    with open(os.path.join(out_dir, "av3_train_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"method": METHOD, "round": int(round_no), "train_size": int(len(train_df)),
                   "train_rids": train_df["rid"].astype(str).tolist(), "seed": int(a.seed), "k": int(a.k),
                   "duration_s": time.time() - t0, "tool": "av4",
                   "speed": {"save_ckpt": a.save_ckpt, "group_by_length": a.group_by_length, "liger": a.liger,
                             "train_max_tokens": a.train_max_tokens},
                   "grad_ckpt": not a.no_grad_ckpt,
                   "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                   "hparams": {"epochs": a.epochs, "lr": a.lr, "batch": a.batch, "grad_accum": a.grad_accum,
                               "lora_r": a.lora_r, "lora_alpha": a.lora_alpha, "lora_dropout": a.lora_dropout}},
                  f, ensure_ascii=False)
    log(f"Xong train vòng {round_no}", secs=f"{time.time() - t0:.0f}", adapter=out_dir)
    return True


def do_eval(a, cfg, root, df, round_no, round_log) -> List[Dict]:
    ad = adapter_dir(root, round_no)
    if not has_adapter(ad):
        die(f"Chưa có adapter {ad}. Chạy train trước.")
    entry = {"method": METHOD, "round": int(round_no), "adapter": ad, "train_size": int(len(labeled(df, "train"))),
             "k": int(a.k), "seed": int(a.seed), "timestamp": time.time()}
    for sp in a.splits:
        ev = labeled(df, sp)
        if ev.empty:
            continue
        res = evaluate_adapter(ad, ev, sp, cfg, desc=f"{sp.upper()} r{round_no}")
        entry.update({f"{sp}_{k}": v for k, v in res["metrics"].items()})
        pred_dir = os.path.join(root, "predictions")
        os.makedirs(pred_dir, exist_ok=True)
        pd.DataFrame({"rid": res["rids"], "label": res["y_true"], "pred": res["y_pred"]}).to_csv(
            os.path.join(pred_dir, f"round_{int(round_no):02d}_{sp}.csv"), index=False, encoding="utf-8-sig")
        log(f"{sp.upper()} vòng {round_no}", macro_f1=f"{res['metrics']['macro_f1']:.4f}", acc=f"{res['metrics']['acc']:.4f}")
    round_log = sorted([e for e in round_log if e.get("round") != entry["round"]] + [entry], key=lambda e: e["round"])
    res_cols = ["round", "train_size", "k"] + [f"{sp}_{m}" for sp in ("val", "test")
                for m in ["macro_f1", "acc"] + [f"f1_{l}" for l in LABELS] + ["n"]]
    rl = pd.DataFrame(round_log)
    rl[[c for c in res_cols if c in rl.columns]].to_csv(os.path.join(root, "results.csv"), index=False, encoding="utf-8-sig")
    return round_log


def do_select(a, cfg, root, df, round_no) -> str:
    sel = selection_path(root, round_no)
    if os.path.exists(sel) and not a.force_select:
        log(f"Đã có mẫu vòng {round_no} -> dùng lại (thêm --force-select để chọn lại)", file=sel)
        return sel
    pool = unlabeled_pool(df)
    n = min(int(a.k), len(pool))
    if n == 0:
        die("POOL không còn câu chưa gán nhãn.")
    rng = np.random.default_rng(int(a.seed) * 1000 + int(round_no))   # cùng công thức av3 -> tái lập được
    picked = pool.iloc[np.sort(rng.choice(len(pool), size=n, replace=False))].copy()
    cols = ["rid", "report", "page", "sentence"]
    cands = picked[cols].copy()
    oracle: Dict[str, str] = load_bank()
    for path in a.oracle or []:
        inc = read_label_csv(path)
        oracle.update(dict(zip(inc["rid"], inc["label"])))
    cands["label"] = [oracle.get(r, "") for r in cands["rid"]]
    os.makedirs(os.path.dirname(sel), exist_ok=True)
    cands.to_csv(sel, index=False, encoding="utf-8-sig")
    log(f"Đã chọn ngẫu nhiên {len(cands)} câu", prefilled=int((cands["label"] != "").sum()), file=sel)
    return sel


def _label_hint(a, sel):
    print(f"\n👉 Điền cột 'label' (E/S/G/N) trong:\n   {sel}\n"
          f"   rồi chạy:  python src/av4.py merge" + (f" --root {a.root}" if a.root else "") + "\n")


def cmd_train(a):
    root = _root(a); cfg = a
    df, round_no, _ = load_state(root)
    do_train(a, cfg, root, df, round_no)


def cmd_eval(a):
    root = _root(a)
    df, round_no, round_log = load_state(root)
    r = a.round or round_no
    round_log = do_eval(a, a, root, df, r, round_log)
    save_state(root, df, round_no, round_log)


def cmd_select(a):
    root = _root(a)
    df, round_no, round_log = load_state(root)
    sel = do_select(a, a, root, df, round_no)
    _label_hint(a, sel)


def cmd_round(a):
    root = _root(a)
    df, round_no, round_log = load_state(root)
    log(f"=== Vòng {round_no} (random, K={a.k}) ===", root=root)
    do_train(a, a, root, df, round_no)
    round_log = do_eval(a, a, root, df, round_no, round_log)
    save_state(root, df, round_no, round_log)
    sel = do_select(a, a, root, df, round_no)
    _print_status(root, df, round_no, round_log)
    _label_hint(a, sel)


def cmd_merge(a):
    root = _root(a)
    df, round_no, round_log = load_state(root)
    sel = selection_path(root, round_no)
    path = a.labels or sel
    if not os.path.exists(path):
        die(f"Không thấy file nhãn {path}. Chạy select/round trước hoặc chỉ định --labels.")
    inc = read_label_csv(path)
    expected = set(pd.read_csv(sel, dtype={"rid": str}, encoding="utf-8-sig")["rid"].astype(str)) if os.path.exists(sel) else set()
    # câu trong mẫu chưa có nhãn ở file nhưng đã có trong kho (vd. vừa add-labels) -> lấy từ kho
    bank = load_bank()
    fill = {r: bank[r] for r in expected - set(inc["rid"]) if r in bank}
    if fill:
        inc = pd.concat([inc, pd.DataFrame({"rid": list(fill), "label": list(fill.values())})], ignore_index=True)
        log(f"Lấy {len(fill)} nhãn từ kho {LABEL_BANK}")
    if inc.empty:
        die(f"{path}: không có nhãn hợp lệ (E/S/G/N). Điền cột label trước khi merge.")
    if expected:
        missing = expected - set(inc["rid"])
        outside = set(inc["rid"]) - expected
        if missing and not a.allow_partial:
            die(f"Còn {len(missing)}/{len(expected)} câu của mẫu vòng {round_no} chưa có nhãn hợp lệ. "
                f"Điền đủ hoặc thêm --allow-partial.")
        if outside:
            log(f"⚠️ {len(outside)} rid không thuộc mẫu vòng này (vẫn merge)")
    rid_to_ix = {r: ix for ix, r in zip(df.index, df["rid"].astype(str))}
    applied = 0
    for rid, lab in zip(inc["rid"], inc["label"]):
        ix = rid_to_ix.get(rid)
        if ix is not None:
            df.loc[ix, "label"] = lab
            df.loc[ix, "split"] = "train"
            applied += 1
    save_state(root, df, round_no + 1, round_log)
    add_to_bank(dict(zip(inc["rid"], inc["label"])), source=f"merge {METHOD} r{round_no}")
    log(f"Merge {applied} nhãn -> TRAIN. Sang vòng {round_no + 1}", train=len(labeled(df, "train")))


def cmd_add_labels(a):
    total = {}
    for path in a.files:
        inc = read_label_csv(path)
        log(f"Đọc {len(inc)} nhãn hợp lệ", file=path)
        total.update(dict(zip(inc["rid"], inc["label"])))
    if not total:
        die("Không có nhãn hợp lệ (E/S/G/N) trong các file.")
    add_to_bank(total, source=",".join(a.files))


def _export_filter(with_adapters: bool):
    weight_ext = (".safetensors", ".bin", ".pt", ".pth")

    def f(ti):
        parts = ti.name.split("/")
        if any(p.startswith("checkpoint-") for p in parts):          # checkpoint giữa chừng: luôn bỏ
            return None
        if not with_adapters and ti.isfile() and ti.name.endswith(weight_ext):
            return None
        return ti
    return f


def cmd_export(a):
    import tarfile
    items = [x for x in (_root(a), CACHE_ROOT, LABEL_BANK) if os.path.exists(x)]
    items += [x for x in a.extra or [] if os.path.exists(x)]
    if not items:
        die("Không có gì để export.")
    os.makedirs("exports", exist_ok=True)
    out = a.out or os.path.join("exports", f"av4_results_{time.strftime('%Y%m%d_%H%M%S')}.tar.gz")
    with tarfile.open(out, "w:gz") as tar:
        for it in items:
            tar.add(it, filter=_export_filter(a.with_adapters))
    size = os.path.getsize(out) / 1e6
    log("Đã export", file=out, size_mb=f"{size:.1f}", adapters="có" if a.with_adapters else "không",
        items=",".join(items))
    print(f"\n👉 Tải về máy bạn:  scp -P <PORT> root@<IP>:{os.path.abspath(out)} .\n")


def cmd_import(a):
    import tarfile
    with tarfile.open(a.archive, "r:gz") as tar:
        names = tar.getnames()
        tops = sorted({n.split("/")[0] for n in names})
        clash = [t for t in tops if os.path.exists(t)]
        if clash and not a.force:
            die(f"Đã tồn tại: {clash}. Thêm --force để ghi đè (file trùng tên bị thay bằng bản trong archive).")
        for n in names:   # chặn đường dẫn tuyệt đối / '..'
            if n.startswith("/") or ".." in n.split("/"):
                die(f"Archive có đường dẫn không an toàn: {n}")
        try:
            tar.extractall(".", filter="data")
        except TypeError:   # Python < 3.12
            tar.extractall(".")
    log("Đã import", archive=a.archive, items=",".join(tops))
    for t in tops:
        if os.path.exists(os.path.join(t, "state_master.csv")):
            _print_status(t, *load_state(t))


# ===================== CLI =====================

def build_parser() -> argparse.ArgumentParser:
    model = argparse.ArgumentParser(add_help=False)
    g = model.add_argument_group("model / scoring")
    g.add_argument("--base-model", default=DEFAULT_BASE)
    g.add_argument("--4bit", dest="use_4bit", action="store_true", help="QLoRA 4-bit (mặc định bf16)")
    g.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    g.add_argument("--score-bs", type=int, default=64, help="batch khi scoring")
    g.add_argument("--max-len", type=int, default=256, help="max token/câu khi scoring")

    strat = argparse.ArgumentParser(add_help=False)
    g = strat.add_argument_group("thí nghiệm")
    g.add_argument("--root", default=None, help=f"thư mục thí nghiệm (mặc định {DEFAULT_ROOT})")
    g.add_argument("--k", type=int, default=DEFAULT_K, help=f"số câu bốc ngẫu nhiên mỗi vòng (mặc định {DEFAULT_K})")
    g.add_argument("--seed", type=int, default=2025, help="seed random sampling")

    train = argparse.ArgumentParser(add_help=False)
    g = train.add_argument_group("train (mặc định giống av3)")
    g.add_argument("--epochs", type=int, default=4)
    g.add_argument("--batch", type=int, default=10)
    g.add_argument("--grad-accum", type=int, default=2)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--lora-r", type=int, default=32)
    g.add_argument("--lora-alpha", type=int, default=32)
    g.add_argument("--lora-dropout", type=float, default=0.05)
    g.add_argument("--no-grad-ckpt", action="store_true", help="tắt gradient checkpointing (nhanh hơn, tốn VRAM)")
    g.add_argument("--save-ckpt", action="store_true", help="lưu checkpoint mỗi epoch (tốn ~1GB/epoch; không đổi kết quả)")
    g.add_argument("--group-by-length", action="store_true")
    g.add_argument("--liger", action="store_true")
    g.add_argument("--train-max-tokens", type=int, default=0)
    g.add_argument("--overwrite", action="store_true", help="train lại dù đã có adapter vòng này")

    ev = argparse.ArgumentParser(add_help=False)
    ev.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])

    sel = argparse.ArgumentParser(add_help=False)
    sel.add_argument("--force-select", action="store_true", help="chọn lại dù đã có mẫu vòng này")
    sel.add_argument("--oracle", nargs="*", help="CSV rid,label có sẵn để điền trước nhãn")

    p = argparse.ArgumentParser(description="av4 – CLI Active Learning random sampling",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", parents=[strat], help="nạp CSV, tạo state vòng 1")
    s.add_argument("--data", required=True)
    s.add_argument("--make-split", action="store_true", help="tạo lại split (mặc định dùng cột split có sẵn)")
    s.add_argument("--n-train", type=int, default=500)
    s.add_argument("--n-val", type=int, default=1500)
    s.add_argument("--n-test", type=int, default=998)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)

    sub.add_parser("status", parents=[strat], help="xem tiến độ").set_defaults(fn=cmd_status)
    sub.add_parser("train", parents=[strat, model, train], help="train LoRA vòng hiện tại").set_defaults(fn=cmd_train)
    s = sub.add_parser("eval", parents=[strat, model, ev], help="đánh giá adapter vòng hiện tại")
    s.add_argument("--round", type=int, default=None)
    s.set_defaults(fn=cmd_eval)
    sub.add_parser("select", parents=[strat, model, sel], help="bốc ngẫu nhiên K câu cho chuyên gia gán nhãn").set_defaults(fn=cmd_select)
    sub.add_parser("round", parents=[strat, model, train, ev, sel], help="train -> eval -> select").set_defaults(fn=cmd_round)
    s = sub.add_parser("merge", parents=[strat], help="gộp nhãn vào TRAIN, sang vòng mới")
    s.add_argument("--labels", default=None, help="CSV rid,label (mặc định file mẫu của vòng)")
    s.add_argument("--allow-partial", action="store_true")
    s.set_defaults(fn=cmd_merge)

    s = sub.add_parser("add-labels", help=f"nạp nhãn (CSV rid,label) vào kho {LABEL_BANK}")
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_add_labels)

    s = sub.add_parser("export", parents=[strat], help="đóng gói kết quả (state, mẫu, log, cache, kho nhãn) thành .tar.gz")
    s.add_argument("--with-adapters", action="store_true", help="kèm trọng số adapter (~0.3GB/vòng)")
    s.add_argument("--extra", nargs="*", help="file/thư mục thêm, vd. run.log")
    s.add_argument("--out", default=None)
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("import", help="khôi phục kết quả từ file export")
    s.add_argument("archive")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_import)
    return p


def main():
    global _LOG_FILE
    a = build_parser().parse_args()
    _LOG_FILE = os.path.join(a.root or DEFAULT_ROOT, "av4_log.jsonl") if hasattr(a, "root") \
        else os.path.join(CACHE_ROOT, "av4_log.jsonl")
    a.fn(a)


if __name__ == "__main__":
    main()
