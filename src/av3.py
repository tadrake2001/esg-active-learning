"""
AL Orchestrator v3 – Qwen3-4B (bf16 LoRA): RANDOM SAMPLING vs UNCERTAINTY, nhiều vòng, cùng một code.

Chọn chiến lược ở sidebar; mỗi chiến lược có thư mục riêng (adapter + state) để chạy song song không lẫn.
Quy trình mỗi vòng (như av2, chỉ khác bước chọn mẫu):
  1) Train LoRA trên TRAIN                       -> <lora_root>/round_XX
  2) Đánh giá VAL (+ TEST tuỳ chọn)              -> round_log
  3) Chọn K câu từ POOL:
       random      – ngẫu nhiên, seed cố định (tái lập được)
       uncertainty – chấm POOL bằng adapter vòng này, lấy K câu có max-prob thấp nhất (như av2)
     -> export cho chuyên gia gán nhãn
  4) Import nhãn (rid,label) -> gộp vào TRAIN, tăng vòng

Tab "So sánh": đánh giá lại adapter của cả 2 phương pháp
bằng CÙNG một hàm scoring, trên cùng VAL/TEST, + paired bootstrap cho chênh lệch macro-F1.

Khác biệt so với av2 (sửa lỗi, không đổi phương pháp train):
  - Scoring không còn để LoRA "dính" vào base model đang cache (av2 gọi PeftModel.from_pretrained
    trên base cache mà không gỡ ra -> lần score/train sau chạy trên model đã bị chèn LoRA cũ).
  - Cắt câu dài TRƯỚC khi ghép prompt (av2 cắt cả chuỗi -> có thể mất token nhãn ở cuối).
  - Scoring chỉ cần 1 forward/prompt (nhãn 1 token) và chỉ lấy logits vị trí cuối -> nhanh ~4x, ít VRAM.
  - Không lồng st.status (av2 lồng status -> lỗi Streamlit khi đánh giá VAL).
  - Trạng thái (master CSV, round_log, mẫu từng vòng) được lưu ra đĩa để chạy nhiều phiên.
"""
from __future__ import annotations
import os, json, time, gc, re, hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from datasets import Dataset

import transformers
from packaging import version as _version
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from transformers import BitsAndBytesConfig
    HAVE_BNB = True
except Exception:
    HAVE_BNB = False
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

# ---- TRL safe imports (giống av2 để quá trình train giống hệt) ----
try:
    from trl import SFTTrainer, SFTConfig  # new layout
except Exception:
    try:
        from trl.trainer import SFTTrainer
        from trl.trainer.sft_config import SFTConfig
    except Exception:
        SFTTrainer = None
        SFTConfig = None

# ===================== Config =====================
DEFAULT_BASE = "Qwen3-4B"   # hf download Qwen/Qwen3-4B --local-dir Qwen3-4B
STRATEGIES = ["random", "uncertainty"]
DEFAULT_ROOTS = {"random": "qwen3_4b_lora_random", "uncertainty": "qwen3_4b_lora_uncertainty"}
CACHE_ROOT = "av3_cache"    # cache kết quả đánh giá, dùng chung cho mọi phương pháp
LABELS = ["E", "S", "G", "N"]
LABEL_VARIANTS = [" " + lab for lab in LABELS]  # khớp token kiểu "ĠE" như lúc train (prompt + " " + lab)
TOKEN_CAP = 10000
PRED_COLS = ["pred_label", "pred_conf", "pred_pE", "pred_pS", "pred_pG", "pred_pN"]

# ---- Tương thích transformers v4 / v5 ----
TF_VER = _version.parse(transformers.__version__)
DTYPE_KW = "dtype" if TF_VER >= _version.parse("4.56.0") else "torch_dtype"  # v4.56+ đổi tên, v5 bỏ torch_dtype
TOK_KW = {"use_fast": False} if TF_VER.major < 5 else {}                   # v5 bỏ tách slow/fast tokenizer

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
torch.backends.cuda.matmul.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


# ===================== Prompting (giữ nguyên av2) =====================

def build_prompt(sentence: str) -> str:
    return (
        "Bạn là bộ phân loại ESG. Hãy trả lời CHỈ MỘT KÝ TỰ trong [E,S,G,N]: "
        "E=Environment, S=Social, G=Governance, N=None.\n"
        f"Câu: {sentence}\n"
        f"Nhãn:"
    )


# ===================== Base model =====================

def get_bnb(use_4bit: bool):
    if not use_4bit or not HAVE_BNB:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def is_prequantized(path: str) -> bool:
    """Thư mục base đã được lưu sẵn dạng 4-bit (xem env/save_4bit_base.py) -> không quantize lại."""
    p = os.path.join(path, "config.json")
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return "quantization_config" in json.load(f)


@st.cache_resource(show_spinner=False)
def load_base_model(base_model: str, use_4bit: bool, attn_backend: str):
    extra = {}
    if attn_backend in ("flash_attention_2", "sdpa"):
        extra["attn_implementation"] = attn_backend
    extra[DTYPE_KW] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="auto",
        quantization_config=None if is_prequantized(base_model) else get_bnb(use_4bit),
        **extra,
    )
    tok = AutoTokenizer.from_pretrained(base_model, **TOK_KW)
    tok.model_max_length = TOKEN_CAP
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        st.session_state["attn_used"] = getattr(model.config, "_attn_implementation", "unknown")
    except Exception:
        st.session_state["attn_used"] = "unknown"
    return tok, model


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def has_adapter(d: str) -> bool:
    return bool(d) and os.path.exists(os.path.join(d, "adapter_config.json"))


# ===================== SFT Dataset & Training (giống av2) =====================

def make_sft_dataset(df_lab: pd.DataFrame, tok=None, max_tokens: int = 0) -> Dataset:
    df_lab = df_lab[df_lab["label"].astype(str).str.strip().str.upper().isin(LABELS)]
    sents = [str(s).strip() for s in df_lab["sentence"]]
    if tok is not None and max_tokens > 0:
        sents = _truncate_sentences(tok, sents, max_tokens)
    texts = [build_prompt(s) + " " + str(l).strip().upper() for s, l in zip(sents, df_lab["label"])]
    if not texts:
        raise ValueError("Không có dòng hợp lệ để train.")
    return Dataset.from_dict({"text": texts})


def _make_args(cls, **kw):
    """Tạo TrainingArguments/SFTConfig chạy được cả transformers v4 lẫn v5
    (v5 gộp warmup_ratio vào warmup_steps dạng float)."""
    try:
        return cls(**kw)
    except TypeError as e:
        if "warmup_ratio" in str(e) and "warmup_ratio" in kw:
            kw["warmup_steps"] = kw.pop("warmup_ratio")
            return cls(**kw)
        raise


def train_lora(df_lab: pd.DataFrame, base_model: str, out_dir: str,
               epochs: int, lr: float, batch_size: int,
               lora_r: int, lora_alpha: int, lora_dropout: float,
               use_4bit: bool, attn_backend: str, use_ckpt: bool, grad_accum: int,
               speed: Optional[Dict] = None):
    """Giữ nguyên cấu hình train của av2 để so sánh công bằng (chỉ khác chiến lược chọn mẫu).
    Thêm try/finally: luôn xoá cache base model sau train (kể cả khi lỗi) để không dùng lại model đã bị chèn LoRA.

    speed (tuỳ chọn tăng tốc, mặc định = hành vi av2):
      save_ckpt        – lưu checkpoint mỗi epoch (av2: True). Tắt không đổi adapter cuối, chỉ bớt ghi đĩa.
      group_by_length  – gom câu cùng độ dài vào 1 batch -> ít padding (đổi thứ tự batch).
      liger            – Liger kernel (fused RMSNorm/SwiGLU/RoPE/CE), cần `pip install liger-kernel`.
      train_max_tokens – cắt câu train về N token (0 = không cắt như av2).
    """
    speed = speed or {}
    extra_args = {"save_strategy": "epoch" if speed.get("save_ckpt", True) else "no"}
    if speed.get("group_by_length"):
        extra_args["group_by_length"] = True
    if speed.get("liger"):
        extra_args["use_liger_kernel"] = True
    try:
        tok, base = load_base_model(base_model, use_4bit, attn_backend)
        if use_4bit:
            base = prepare_model_for_kbit_training(base)
        if use_ckpt:
            try:
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                base.gradient_checkpointing_enable()
            base.config.use_cache = False
            if not use_4bit:
                # bf16 + PEFT + checkpointing: embedding bị freeze -> cần bật grad cho input (4-bit đã làm trong prepare_model_for_kbit_training)
                base.enable_input_require_grads()

        lcfg = LoraConfig(
            r=int(lora_r), lora_alpha=int(lora_alpha), lora_dropout=float(lora_dropout), bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lcfg)
        ds = make_sft_dataset(df_lab, tok, int(speed.get("train_max_tokens", 0) or 0))

        trainer = None
        if SFTTrainer is not None and SFTConfig is not None:
            sft = _make_args(
                SFTConfig,
                output_dir=out_dir,
                num_train_epochs=int(epochs),
                per_device_train_batch_size=int(batch_size),
                gradient_accumulation_steps=int(grad_accum),
                learning_rate=float(lr),
                lr_scheduler_type="cosine",
                warmup_ratio=0.06,
                weight_decay=0.01,
                logging_steps=20,
                optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
                packing=False,
                report_to=[],
                **extra_args,
            )
            try:
                trainer = SFTTrainer(model=model, train_dataset=ds, args=sft, dataset_text_field="text")
            except TypeError:
                try:
                    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=sft, dataset_text_field="text")
                except TypeError:
                    trainer = None

        if trainer is not None:
            trainer.train()
            trainer.model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            return

        # Fallback: Transformers.Trainer
        from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling

        def tok_fn(batch):
            return tok(batch["text"], truncation=True, max_length=tok.model_max_length, padding=False)

        tok_ds = ds.map(tok_fn, batched=True, remove_columns=["text"])
        collator = DataCollatorForLanguageModeling(tok, mlm=False)
        args = _make_args(
            TrainingArguments,
            output_dir=out_dir,
            num_train_epochs=int(epochs),
            per_device_train_batch_size=int(batch_size),
            gradient_accumulation_steps=int(grad_accum),
            learning_rate=float(lr),
            lr_scheduler_type="cosine",
            warmup_ratio=0.06,
            weight_decay=0.01,
            logging_steps=20,
            report_to=[],
            optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
            fp16=False,
            bf16=torch.cuda.is_available(),
            **extra_args,
        )
        trainer = Trainer(model=model, args=args, train_dataset=tok_ds, data_collator=collator)
        trainer.train()
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
    finally:
        load_base_model.clear()
        free_gpu()


# ===================== Logging =====================

def _log_event(msg: str, **kv):
    if "score_log" not in st.session_state:
        st.session_state.score_log = []
    entry = {"ts": time.time(), "msg": msg}
    entry.update(kv)
    st.session_state.score_log.append(entry)


# ===================== Scoring =====================

def _input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def _is_oom(e: Exception) -> bool:
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e).lower()


def _truncate_sentences(tok, texts: List[str], max_tokens: int) -> List[str]:
    """Cắt CÂU (không phải cả prompt) về tối đa max_tokens token -> nhãn ở cuối không bao giờ bị cắt."""
    ids_list = tok(list(texts), add_special_tokens=False)["input_ids"]
    out = []
    for s, ids in zip(texts, ids_list):
        out.append(tok.decode(ids[:max_tokens], skip_special_tokens=True) if len(ids) > max_tokens else s)
    return out


def _forward_tail_logits(model, input_ids, attention_mask, keep: int):
    """Forward với left-padding, chỉ trả logits của `keep` vị trí cuối: [B, keep, V]."""
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
    for kw in ("logits_to_keep", "num_logits_to_keep"):
        try:
            return model(**kwargs, **{kw: keep}).logits[:, -keep:, :]
        except TypeError:
            continue
    return model(**kwargs).logits[:, -keep:, :]


@torch.no_grad()
def _score_prompts(prompts: List[str], tok, model, batch_size: int, progress_cb=None) -> np.ndarray:
    """Trả ma trận log p(nhãn | prompt) [N, 4] = tổng log-prob chuỗi token nhãn (cùng định nghĩa av2)."""
    device = _input_device(model)
    label_ids = [tok.encode(v, add_special_tokens=False) for v in LABEL_VARIANTS]
    single = all(len(x) == 1 for x in label_ids)
    max_ll = max(len(x) for x in label_ids)

    n = len(prompts)
    order = np.argsort([len(p) for p in prompts], kind="stable")
    scores = np.full((n, len(LABELS)), -1e9, dtype=np.float64)
    i, cur_bs = 0, max(1, int(batch_size))
    amp = dict(device_type="cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16)

    while i < n:
        j = min(i + cur_bs, n)
        idx = order[i:j]
        try:
            if single:
                # 1 forward / prompt: logits ở token cuối của prompt dự đoán token nhãn kế tiếp
                enc = tok([prompts[k] for k in idx], return_tensors="pt", padding=True, pad_to_multiple_of=8)
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.inference_mode(), torch.amp.autocast(**amp):
                    lg = _forward_tail_logits(model, enc["input_ids"], enc["attention_mask"], 1)
                lp = lg[:, -1, :].float().log_softmax(dim=-1)
                tgt = torch.tensor([x[0] for x in label_ids], device=lp.device)
                scores[idx] = lp[:, tgt].cpu().numpy()
                del enc, lg, lp
            else:
                # Nhãn nhiều token: ghép prompt + nhãn, teacher forcing trên đuôi chuỗi
                cand, owner, labi = [], [], []
                for r, k in enumerate(idx):
                    for li, v in enumerate(LABEL_VARIANTS):
                        cand.append(prompts[k] + v); owner.append(r); labi.append(li)
                enc = tok(cand, return_tensors="pt", padding=True, pad_to_multiple_of=8)
                enc = {k: v.to(device) for k, v in enc.items()}
                keep = max_ll + 1
                with torch.inference_mode(), torch.amp.autocast(**amp):
                    lg = _forward_tail_logits(model, enc["input_ids"], enc["attention_mask"], keep)
                lp = lg.float().log_softmax(dim=-1)  # [C, keep, V]
                ids = enc["input_ids"]
                T = ids.size(1)
                block = np.full((len(idx), len(LABELS)), -1e9)
                for c in range(len(cand)):
                    ll = len(label_ids[labi[c]])
                    s = 0.0
                    for t in range(ll):
                        target = int(ids[c, T - ll + t].item())
                        s += float(lp[c, keep - ll + t - 1, target].item())
                    block[owner[c], labi[c]] = s
                scores[idx] = block
                del enc, lg, lp
            i = j
            if progress_cb:
                progress_cb(i, n, cur_bs)
        except RuntimeError as e:
            if not _is_oom(e) or cur_bs == 1:
                raise
            free_gpu()
            _log_event("oom_backoff", old_bs=int(cur_bs), new_bs=int(max(1, cur_bs // 2)))
            cur_bs = max(1, cur_bs // 2)
    return scores


def score_texts(texts: List[str], cfg: Dict, lora_dir: str, label: str = "Scoring") -> List[Dict]:
    """Chấm điểm danh sách câu với base (+ adapter nếu có). LoRA luôn được gỡ khỏi base cache sau khi xong."""
    if lora_dir and not has_adapter(lora_dir):
        raise FileNotFoundError(f"Không thấy adapter_config.json trong '{lora_dir}'")
    tok, base = load_base_model(cfg["base_model"], cfg["use_4bit"], cfg["attn_backend"])
    model = PeftModel.from_pretrained(base, lora_dir) if lora_dir else base
    model.eval()

    old_side = tok.padding_side
    tok.padding_side = "left"
    bar = st.progress(0, text=f"{label}: 0/{len(texts)}")
    t0 = time.time()

    def cb(done, total, bs):
        eta = (time.time() - t0) * (total - done) / max(1, done)
        bar.progress(int(done * 100 / max(1, total)), text=f"{label}: {done}/{total} — còn ~{eta:,.0f}s (bs={bs})")

    _log_event("score_start", label=label, total=len(texts), adapter=lora_dir or "(base)")
    try:
        sents = _truncate_sentences(tok, [str(s) for s in texts], int(cfg["max_len"]))
        scores = _score_prompts([build_prompt(s) for s in sents], tok, model, cfg["score_bs"], cb)
    finally:
        tok.padding_side = old_side
        if lora_dir:
            try:
                model.unload()  # gỡ LoRA, trả base về nguyên trạng
                for attr in ("peft_config", "_hf_peft_config_loaded"):
                    if hasattr(base, attr):
                        delattr(base, attr)
            except Exception:
                load_base_model.clear()  # không gỡ được -> bỏ cache, lần sau load lại base sạch
        del model
        free_gpu()
    _log_event("score_end", label=label, total=len(texts), duration=time.time() - t0)

    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    rows = []
    for p in probs:
        k = int(p.argmax())
        rows.append({"pred_label": LABELS[k], "pred_conf": float(p[k]),
                     "pred_pE": float(p[0]), "pred_pS": float(p[1]), "pred_pG": float(p[2]), "pred_pN": float(p[3])})
    return rows


# ===================== Metrics =====================

def _to_idx(labels: List[str]) -> np.ndarray:
    m = {l: i for i, l in enumerate(LABELS)}
    return np.array([m.get(str(x).strip().upper(), -1) for x in labels], dtype=np.int64)


def _f1_per_class(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
    """Cùng công thức eps với f1_macro của av2 (số liệu so được với log cũ)."""
    eps = 1e-9
    K = len(LABELS)
    ok = (yt >= 0) & (yp >= 0)
    cm = np.bincount(yt[ok] * K + yp[ok], minlength=K * K).reshape(K, K).astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    # tp/fp tính trên toàn bộ dòng; dòng nhãn lạ (-1) đếm như sai
    fp += np.array([np.sum((yp == k) & (yt < 0)) for k in range(K)])
    fn += np.array([np.sum((yt == k) & (yp < 0)) for k in range(K)])
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    return 2 * prec * rec / (prec + rec + eps)


def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    yt, yp = _to_idx(y_true), _to_idx(y_pred)
    f1 = _f1_per_class(yt, yp)
    out = {"macro_f1": float(f1.mean()), "acc": float(np.mean(yt == yp)) if len(yt) else 0.0, "n": int(len(yt))}
    for lab, v in zip(LABELS, f1):
        out[f"f1_{lab}"] = float(v)
    return out


def paired_bootstrap(y_true: List[str], pred_a: List[str], pred_b: List[str],
                     n_boot: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Δ = macroF1(A) − macroF1(B), CI 95% và p-value hai phía theo paired bootstrap."""
    yt, a, b = _to_idx(y_true), _to_idx(pred_a), _to_idx(pred_b)
    n = len(yt)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for r in range(n_boot):
        ix = rng.integers(0, n, n)
        diffs[r] = _f1_per_class(yt[ix], a[ix]).mean() - _f1_per_class(yt[ix], b[ix]).mean()
    obs = _f1_per_class(yt, a).mean() - _f1_per_class(yt, b).mean()
    p = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {"delta": float(obs), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_value": float(p)}


# ===================== Persistence =====================

def _p(root: str, *parts) -> str:
    return os.path.join(root, *parts)


def save_state(root: str):
    os.makedirs(root, exist_ok=True)
    if not st.session_state.df.empty:
        st.session_state.df.to_csv(_p(root, "state_master.csv"), index=False, encoding="utf-8-sig")
    meta = {"round_no": int(st.session_state.round_no), "round_log": st.session_state.round_log, "saved_at": time.time()}
    with open(_p(root, "state_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_state(root: str) -> bool:
    if not os.path.exists(_p(root, "state_master.csv")):
        return False
    st.session_state.df = ensure_cols(pd.read_csv(_p(root, "state_master.csv"), dtype={"rid": str}, encoding="utf-8-sig"))
    if os.path.exists(_p(root, "state_meta.json")):
        with open(_p(root, "state_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        st.session_state.round_no = int(meta.get("round_no", 1))
        st.session_state.round_log = meta.get("round_log", [])
    sel = selection_path(root, st.session_state.round_no)
    if os.path.exists(sel):
        st.session_state.cands = pd.read_csv(sel, dtype={"rid": str}, encoding="utf-8-sig").fillna("")
    return True


def selection_path(root: str, round_no: int) -> str:
    return _p(root, "selections", f"round_{int(round_no):02d}_selected.csv")


def _adapter_mtime(d: str) -> float:
    if not d:
        return 0.0
    return max((os.path.getmtime(_p(d, f)) for f in os.listdir(d) if os.path.isfile(_p(d, f))), default=0.0)


def evaluate_adapter(adapter_dir: str, eval_df: pd.DataFrame, split_name: str, cfg: Dict,
                     cache_root: str, label: str) -> Dict:
    """Đánh giá 1 adapter trên 1 split, có cache trên đĩa (khoá: adapter+mtime, base, max_len, nội dung split)."""
    rids = eval_df["rid"].astype(str).tolist()
    y_true = eval_df["label"].astype(str).str.strip().str.upper().tolist()
    key_src = json.dumps([os.path.abspath(adapter_dir) if adapter_dir else "__base__", _adapter_mtime(adapter_dir),
                          cfg["base_model"], bool(cfg["use_4bit"]), int(cfg["max_len"]), split_name, rids, y_true])
    key = hashlib.md5(key_src.encode("utf-8")).hexdigest()
    cache_dir = _p(cache_root, "eval_cache")
    cache_file = _p(cache_dir, f"{key}.json")
    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)
    rows = score_texts(eval_df["sentence"].astype(str).tolist(), cfg, adapter_dir, label=label)
    y_pred = [r["pred_label"] for r in rows]
    res = {"adapter": adapter_dir, "split": split_name, "metrics": compute_metrics(y_true, y_pred),
           "rids": rids, "y_true": y_true, "y_pred": y_pred, "ts": time.time()}
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    return res


def list_rounds(root: str) -> List[Tuple[int, str]]:
    if not root or not os.path.isdir(root):
        return []
    out = []
    for name in os.listdir(root):
        m = re.fullmatch(r"round_(\d+)", name)
        if m and has_adapter(_p(root, name)):
            out.append((int(m.group(1)), _p(root, name)))
    return sorted(out)


# ===================== Data helpers =====================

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


def labeled(df: pd.DataFrame, split: str) -> pd.DataFrame:
    return df[(df["split"] == split) & (df["label"].isin(LABELS))].copy()


def unlabeled_pool(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["split"] == "pool") & (df["label"].astype(str).str.strip() == "")].copy()


def random_select(df: pd.DataFrame, k: int, seed: int, round_no: int) -> pd.DataFrame:
    """Random sampling không hoàn lại từ POOL chưa gán nhãn. Seed phụ thuộc (seed, vòng) -> tái lập được."""
    pool = unlabeled_pool(df)
    n = min(int(k), len(pool))
    if n == 0:
        return pool.iloc[0:0]
    rng = np.random.default_rng(int(seed) * 1000 + int(round_no))
    pick = np.sort(rng.choice(len(pool), size=n, replace=False))
    return pool.iloc[pick].copy()


def uncertainty_select(df: pd.DataFrame, k: int, cfg: Dict, adapter_dir: str) -> pd.DataFrame:
    """Như av2: chấm toàn bộ POOL chưa gán nhãn, uncert = 1 − max prob, lấy Top-K uncert cao nhất."""
    pool = unlabeled_pool(df)
    if pool.empty:
        return pool
    rows = score_texts(pool["sentence"].astype(str).tolist(), cfg, adapter_dir, label="POOL")
    pred = pd.DataFrame(rows, index=pool.index)
    pool = pool.drop(columns=[c for c in PRED_COLS if c in pool.columns]).join(pred)
    pool["uncert"] = 1.0 - pool["pred_conf"].astype(float)
    return pool.sort_values(["uncert", "rid"], ascending=[False, True], kind="stable").head(int(k)).copy()


def merge_labels(inc: pd.DataFrame) -> Tuple[int, int]:
    """Gộp (rid,label) vào TRAIN. Trả (số dòng áp dụng, số rid không tìm thấy)."""
    base = st.session_state.df.copy()
    rid_to_ix = {r: ix for ix, r in zip(base.index, base["rid"].astype(str))}
    applied, missing = 0, 0
    for rid, lab in zip(inc["rid"].astype(str).str.strip(), inc["label"]):
        ix = rid_to_ix.get(rid)
        if ix is None:
            missing += 1
            continue
        base.loc[ix, "label"] = lab
        base.loc[ix, "split"] = "train"
        applied += 1
    st.session_state.df = base
    return applied, missing


def read_label_csv(file) -> pd.DataFrame:
    inc = pd.read_csv(file, dtype=str, encoding="utf-8-sig")
    inc = inc.rename(columns={c: c.replace("﻿", "") for c in inc.columns})
    cols = {c.lower().strip(): c for c in inc.columns}
    r_col = next((cols.get(c) for c in ["rid", "id"] if c in cols), None)
    l_col = next((cols.get(c) for c in ["label", "nhãn", "tag"] if c in cols), None)
    if not r_col or not l_col:
        raise ValueError("CSV cần có cột rid,label.")
    inc = inc.rename(columns={r_col: "rid", l_col: "label"})[["rid", "label"]]
    inc["rid"] = inc["rid"].astype(str).str.strip()
    inc["label"] = inc["label"].fillna("").astype(str).str.strip().str.upper().replace({"O": "N"})
    return inc[inc["label"].isin(LABELS)].drop_duplicates("rid", keep="last")


# ===================== Streamlit UI =====================

st.set_page_config(page_title="AL v3 – Random vs Uncertainty", layout="wide")
st.title("AL Orchestrator v3 – Qwen3-4B (bf16 LoRA): Random vs Uncertainty")

for k, v in {"df": pd.DataFrame(), "round_no": 1, "round_log": [], "score_log": [], "oracle": {}}.items():
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("Model")
    strategy = st.radio("Chiến lược chọn mẫu", STRATEGIES, horizontal=True,
                        help="Mỗi chiến lược có thư mục + state riêng. Đổi chiến lược = chuyển sang thí nghiệm kia.")
    base_model = st.text_input("Base model (HF path hoặc local)", value=DEFAULT_BASE)
    lora_root = st.text_input(f"LoRA root dir ({strategy})", value=DEFAULT_ROOTS[strategy])
    use_4bit = st.checkbox("Use 4-bit (QLoRA)", value=False,
                           help="Qwen3-4B bf16 chỉ ~8GB → không cần 4-bit trên 5090; bf16 nhanh & chính xác hơn.")
    attn_backend = st.selectbox("Attention backend", ["sdpa", "flash_attention_2"], index=0)
    use_ckpt = st.checkbox("Enable Gradient Checkpointing", value=True,
                           help="Tắt -> train nhanh ~25-30% nhưng tốn VRAM hơn. Qwen3-4B bf16 trên 5090: thử tắt; OOM thì batch 5 × accum 4.")
    if is_prequantized(base_model):
        st.caption("ℹ️ Base đã lưu sẵn dạng 4-bit → bỏ qua bước quantize khi load.")

    st.divider()
    st.header(f"AL – {strategy}")
    seed_train_n = st.number_input("Train seed (≈500)", 100, 5000, 500, step=50)
    val_n = st.number_input("Validation (≈1500)", 100, 10000, 1500, step=50)
    test_n = st.number_input("Test (≈1000)", 100, 10000, 998, step=50)
    topk = st.number_input("K mẫu / vòng", 10, 2000, 200, step=10,
                           help="Giữ GIỐNG NHAU cho cả 2 chiến lược (cùng ngân sách gán nhãn).")
    rand_seed = st.number_input("Random seed", 0, 10_000_000, 2025, step=1, disabled=(strategy != "random"))

    st.divider()
    st.header("Scoring")
    score_bs = st.number_input("Scoring batch size", 1, 512, 64, step=4)
    scoring_max_len = st.number_input("Max token / câu khi scoring", 64, 2048, 256, step=32)

    st.divider()
    st.header("Trạng thái")
    st.write(f"Vòng hiện tại: **{st.session_state.round_no}**")
    cs1, cs2 = st.columns(2)
    if cs1.button("💾 Lưu"):
        save_state(lora_root); st.success("Đã lưu.")
    if cs2.button("📂 Khôi phục"):
        if load_state(lora_root):
            st.success("Đã khôi phục.")
        else:
            st.warning("Chưa có state trong thư mục này.")

# Mỗi thư mục = 1 thí nghiệm: đổi chiến lược/thư mục -> nạp state của thư mục đó (không lẫn dữ liệu)
if st.session_state.get("active_root") != lora_root:
    st.session_state.df, st.session_state.round_no, st.session_state.round_log = pd.DataFrame(), 1, []
    st.session_state.pop("cands", None)
    st.session_state.active_root = lora_root
    if load_state(lora_root):
        st.toast(f"Đã nạp state của '{lora_root}' (vòng {st.session_state.round_no})")

cfg = {"base_model": base_model, "use_4bit": bool(use_4bit), "attn_backend": attn_backend,
       "score_bs": int(score_bs), "max_len": int(scoring_max_len)}

TAB1, TAB2, TAB3, TAB4, TAB5 = st.tabs([
    "1) Dataset & Splits", "2) Train & Đánh giá", f"3) Chọn mẫu ({strategy}) & Gán nhãn",
    "4) So sánh Random vs Uncertainty", "5) Logs",
])

# ===================== TAB 1 =====================
with TAB1:
    st.subheader("Tải/Chuẩn hoá CSV")
    st.caption("Dùng CÙNG master CSV ban đầu cho cả 2 chiến lược (cùng train seed / val / test) để so sánh công bằng.")
    csv = st.file_uploader("CSV (sentence[, label, report, page, rid, split])", type=["csv"])
    if st.button("Load CSV") and csv is not None:
        try:
            st.session_state.df = ensure_cols(pd.read_csv(csv, dtype={"rid": str}, encoding="utf-8-sig"))
            st.session_state.round_no = 1
            st.session_state.round_log = []
            st.session_state.pop("cands", None)
            save_state(lora_root)
            st.success(f"Loaded {len(st.session_state.df)} rows")
        except Exception as e:
            st.error(f"CSV lỗi: {e}")

    df = st.session_state.df
    if not df.empty:
        st.write("**Hiện trạng split:**")
        st.json(df["split"].value_counts().to_dict())

        st.markdown("#### Tạo split theo kích thước (nếu chưa có)")
        if st.button("Tạo split"):
            d = df.copy().sample(frac=1.0, random_state=42).reset_index(drop=True)
            lab_mask = d["label"].isin(LABELS)
            lab, unl = d[lab_mask].copy(), d[~lab_mask].copy()
            t_take = min(int(seed_train_n), len(lab))
            v_take = min(int(val_n), max(0, len(lab) - t_take))
            te_take = min(int(test_n), max(0, len(lab) - t_take - v_take))
            parts = []
            for name, a, b in [("train", 0, t_take), ("val", t_take, t_take + v_take),
                               ("test", t_take + v_take, t_take + v_take + te_take)]:
                p = lab.iloc[a:b].copy(); p["split"] = name; parts.append(p)
            pool = pd.concat([lab.iloc[t_take + v_take + te_take:], unl], axis=0)
            pool["split"] = "pool"
            st.session_state.df = pd.concat(parts + [pool], axis=0).reset_index(drop=True)
            save_state(lora_root)
            st.success("Đã tạo split train/val/test/pool.")

        st.markdown("#### Xem nhanh")
        st.dataframe(st.session_state.df[["rid", "split", "label", "report", "page", "sentence"]].head(200),
                     use_container_width=True)
        st.download_button("⬇️ Tải CSV Master", st.session_state.df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="esg_master_random.csv", mime="text/csv")

# ===================== TAB 2 =====================
with TAB2:
    st.subheader("Huấn luyện LoRA & Đánh giá theo vòng")
    st.caption(f"⚙️ Attention backend: **{st.session_state.get('attn_used', 'n/a')}** — "
               "Giữ hyper-params GIỐNG NHAU cho cả 2 chiến lược để chỉ còn khác biệt ở bước chọn mẫu.")
    col1, col2 = st.columns(2)
    with col1:
        epochs = st.number_input("epochs", 1, 10, 4)
        batch = st.number_input("batch", 1, 64, 10)
        grad_accum = st.number_input("grad accum", 1, 32, 2)
        lr = st.text_input("learning rate", value="1e-4")
        lora_r = st.number_input("LoRA r", 1, 128, 32)
        lora_alpha = st.number_input("LoRA alpha", 1, 512, 32)
        lora_dropout = st.number_input("LoRA dropout", 0.0, 0.5, 0.05)
        st.caption(f"Effective batch = batch × grad accum = **{int(batch) * int(grad_accum)}** "
                   "— giữ GIỐNG NHAU giữa random và uncertainty.")
        with st.expander("⚡ Tăng tốc", expanded=False):
            sp_save_ckpt = st.checkbox("Lưu checkpoint mỗi epoch (như av2)", value=True,
                                       help="Tắt: adapter cuối KHÔNG đổi, chỉ bớt ghi ~1GB/epoch ra đĩa.")
            sp_group = st.checkbox("group_by_length (ít padding)", value=False,
                                   help="Nhanh hơn khi độ dài câu chênh nhiều; đổi thứ tự batch -> kết quả lệch nhẹ so với av2.")
            sp_liger = st.checkbox("Liger kernel (cần pip install liger-kernel)", value=False,
                                   help="Fused kernels: bớt VRAM, nhanh hơn ~10-20%. Lệch số rất nhỏ.")
            sp_maxtok = st.number_input("Cắt câu train về N token (0 = không cắt, như av2)", 0, 4096, 0, step=64,
                                        help="Câu bảng biểu dài trong POOL làm batch bị pad dài. 512 là an toàn.")
    speed = {"save_ckpt": bool(sp_save_ckpt), "group_by_length": bool(sp_group),
             "liger": bool(sp_liger), "train_max_tokens": int(sp_maxtok)}
    with col2:
        out_dir = os.path.join(lora_root, f"round_{st.session_state.round_no:02d}")
        df = st.session_state.df
        n_train = len(labeled(df, "train")) if not df.empty else 0
        st.write(f"**Vòng:** {st.session_state.round_no} — **TRAIN có nhãn:** {n_train}")
        st.text_input("Adapter output dir", value=out_dir, disabled=True)
        overwrite = st.checkbox("Cho phép ghi đè adapter vòng này nếu đã có", value=False)
        eval_test_each = st.checkbox("Đánh giá cả TEST mỗi vòng (để vẽ learning curve)", value=True)
        b_train = st.button("1️⃣ Train LoRA trên TRAIN")
        b_eval = st.button("2️⃣ Đánh giá VAL (+TEST)")
        b_both = st.button("▶️ Train + Đánh giá")

    def do_train():
        df = st.session_state.df
        train_df = labeled(df, "train")
        if train_df.empty:
            st.error("TRAIN rỗng hoặc thiếu nhãn."); return False
        if has_adapter(out_dir) and not overwrite:
            st.warning(f"Đã có adapter ở {out_dir}. Tick 'Cho phép ghi đè' nếu muốn train lại."); return True
        with st.spinner(f"Training LoRA trên {len(train_df)} câu…"):
            t0 = time.time()
            train_lora(train_df, base_model=base_model, out_dir=out_dir,
                       epochs=int(epochs), lr=float(lr), batch_size=int(batch), grad_accum=int(grad_accum),
                       lora_r=int(lora_r), lora_alpha=int(lora_alpha), lora_dropout=float(lora_dropout),
                       use_4bit=bool(use_4bit), attn_backend=attn_backend, use_ckpt=bool(use_ckpt), speed=speed)
        with open(os.path.join(out_dir, "av3_train_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"method": strategy, "round": int(st.session_state.round_no), "train_size": int(len(train_df)),
                       "train_rids": train_df["rid"].astype(str).tolist(), "seed": int(rand_seed), "k": int(topk),
                       "duration_s": time.time() - t0, "speed": speed, "grad_ckpt": bool(use_ckpt),
                       "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                       "hparams": {"epochs": int(epochs), "lr": float(lr), "batch": int(batch), "grad_accum": int(grad_accum),
                                   "lora_r": int(lora_r), "lora_alpha": int(lora_alpha), "lora_dropout": float(lora_dropout)}},
                      f, ensure_ascii=False)
        _log_event("train_done", round=int(st.session_state.round_no), train_size=int(len(train_df)))
        st.success(f"Saved adapter → {out_dir}")
        return True

    def do_eval():
        df = st.session_state.df
        if not has_adapter(out_dir):
            st.error(f"Chưa có adapter ở {out_dir}. Train trước."); return
        entry = {"method": strategy, "round": int(st.session_state.round_no), "adapter": out_dir,
                 "train_size": int(len(labeled(df, "train"))), "k": int(topk), "seed": int(rand_seed),
                 "timestamp": time.time()}
        splits = ["val"] + (["test"] if eval_test_each else [])
        for sp in splits:
            ev_df = labeled(df, sp)
            if ev_df.empty:
                continue
            res = evaluate_adapter(out_dir, ev_df, sp, cfg, CACHE_ROOT, label=f"{sp.upper()} r{st.session_state.round_no}")
            for mk, mv in res["metrics"].items():
                entry[f"{sp}_{mk}"] = mv
        st.session_state.round_log = [e for e in st.session_state.round_log if e.get("round") != entry["round"]] + [entry]
        st.session_state.round_log.sort(key=lambda e: e["round"])
        save_state(lora_root)
        _log_event("eval_done", **{k: v for k, v in entry.items() if k.endswith("macro_f1")})
        st.info(f"Vòng {entry['round']}: VAL macro-F1 = **{entry.get('val_macro_f1', float('nan')):.4f}**"
                + (f", TEST macro-F1 = **{entry['test_macro_f1']:.4f}**" if "test_macro_f1" in entry else ""))

    if st.session_state.df.empty and (b_train or b_eval or b_both):
        st.error("Load CSV & tạo split trước.")
    else:
        if b_train:
            do_train()
        if b_eval:
            do_eval()
        if b_both and do_train():
            do_eval()

    if st.session_state.round_log:
        st.markdown(f"#### Lịch sử vòng ({strategy})")
        rl = pd.DataFrame(st.session_state.round_log)
        show_cols = [c for c in ["round", "train_size", "val_macro_f1", "val_acc", "test_macro_f1", "test_acc", "adapter"] if c in rl.columns]
        st.dataframe(rl[show_cols], use_container_width=True)
        chart_cols = [c for c in ["val_macro_f1", "test_macro_f1"] if c in rl.columns]
        if chart_cols:
            st.line_chart(rl.set_index("round")[chart_cols])

# ===================== TAB 3 =====================
with TAB3:
    st.subheader(f"Chọn mẫu – {strategy} – vòng {st.session_state.round_no}")
    df = st.session_state.df
    if df.empty:
        st.info("Load CSV ở Tab 1 trước.")
    else:
        pool_left = len(unlabeled_pool(df))
        sel_file = selection_path(lora_root, st.session_state.round_no)
        st.write(f"POOL chưa gán nhãn: **{pool_left}** — K = **{int(topk)}**"
                 + (f" — seed = **{int(rand_seed)}**" if strategy == "random" else ""))

        with st.expander("(Tuỳ chọn) Nạp nhãn đã có sẵn – vd. nhãn chuyên gia đã gán ở các vòng av2", expanded=False):
            st.caption("Câu được chọn nào trùng rid sẽ được điền sẵn nhãn → chuyên gia chỉ gán phần còn lại. "
                       "Nhãn vẫn do người gán, không phải nhãn của model, nên không làm lệch kết quả.")
            oracle_files = st.file_uploader("CSV rid,label", type=["csv"], accept_multiple_files=True, key="_oracle")
            if st.button("Nạp nhãn có sẵn") and oracle_files:
                try:
                    for f in oracle_files:
                        inc = read_label_csv(f)
                        st.session_state.oracle.update(dict(zip(inc["rid"], inc["label"])))
                    st.success(f"Đang có {len(st.session_state.oracle)} nhãn sẵn.")
                except Exception as e:
                    st.error(str(e))

        c1, c2 = st.columns([1, 1])
        force = c2.checkbox("Bốc lại (bỏ mẫu đã lưu của vòng này)", value=False)
        btn_label = ("🎲 Chọn ngẫu nhiên K câu cho vòng này" if strategy == "random"
                     else "🎯 Score POOL bằng adapter vòng này & chọn Top-K khó")
        if c1.button(btn_label):
            round_adapter = os.path.join(lora_root, f"round_{st.session_state.round_no:02d}")
            if os.path.exists(sel_file) and not force:
                st.session_state.cands = pd.read_csv(sel_file, dtype={"rid": str}, encoding="utf-8-sig").fillna("")
                st.info("Đã có mẫu của vòng này trên đĩa → dùng lại (tái lập).")
            elif strategy == "uncertainty" and not has_adapter(round_adapter):
                st.error(f"Chưa có adapter {round_adapter}. Train vòng này (Tab 2) trước khi chấm POOL.")
            else:
                if strategy == "random":
                    picked = random_select(df, int(topk), int(rand_seed), int(st.session_state.round_no))
                    cols = ["rid", "report", "page", "sentence"]
                else:
                    picked = uncertainty_select(df, int(topk), cfg, round_adapter)
                    cols = ["rid", "report", "page", "sentence", "uncert"] + PRED_COLS
                cands = picked[cols].copy()
                cands["label"] = [st.session_state.oracle.get(r, "") for r in cands["rid"]]
                os.makedirs(os.path.dirname(sel_file), exist_ok=True)
                cands.to_csv(sel_file, index=False, encoding="utf-8-sig")
                st.session_state.cands = cands
                _log_event(f"{strategy}_select", round=int(st.session_state.round_no), k=int(len(cands)),
                           prefilled=int((cands["label"] != "").sum()))
            save_state(lora_root)

        if "cands" in st.session_state and not st.session_state.cands.empty:
            cands = st.session_state.cands
            n_pre = int((cands["label"].astype(str) != "").sum())
            st.write(f"Mẫu vòng này: **{len(cands)}** câu — đã có nhãn sẵn: **{n_pre}**")
            st.dataframe(cands, use_container_width=True, height=380)
            st.download_button(f"⬇️ Export mẫu {strategy} (CSV, cột label để gán)",
                               cands.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"round_{st.session_state.round_no:02d}_{strategy}_candidates.csv", mime="text/csv")
            if n_pre == len(cands) and st.button("✅ Đủ nhãn sẵn → Merge vào TRAIN & tăng vòng"):
                applied, _ = merge_labels(cands[["rid", "label"]])
                st.session_state.round_no += 1
                st.session_state.pop("cands", None)
                save_state(lora_root)
                st.success(f"Merge {applied} nhãn → TRAIN. Vòng hiện tại: {st.session_state.round_no}")

        st.divider()
        st.markdown("#### Nhập nhãn chuyên gia & gộp vào TRAIN")
        up = st.file_uploader("CSV rid,label (kết quả gán nhãn mẫu vòng này)", type=["csv"], key="_imp_lbl_v3")
        if st.button("Merge vào TRAIN & tăng vòng"):
            if up is None:
                st.error("Chọn file CSV trước.")
            else:
                try:
                    inc = read_label_csv(up)
                    sel_rids = set(st.session_state.cands["rid"].astype(str)) if "cands" in st.session_state else set()
                    outside = int((~inc["rid"].isin(sel_rids)).sum()) if sel_rids else 0
                    if sel_rids and len(inc) < len(sel_rids):
                        st.warning(f"Chỉ có {len(inc)}/{len(sel_rids)} nhãn hợp lệ cho mẫu vòng này.")
                    if outside:
                        st.warning(f"{outside} rid không thuộc mẫu của vòng này (vẫn merge).")
                    applied, missing = merge_labels(inc)
                    st.session_state.round_no += 1
                    st.session_state.pop("cands", None)
                    save_state(lora_root)
                    st.success(f"Merge {applied} nhãn → TRAIN ({missing} rid không tìm thấy). "
                               f"Vòng hiện tại: {st.session_state.round_no}")
                except Exception as e:
                    st.error(str(e))

        st.markdown("#### Kiểm tra nhanh")
        st.json({k: int(v) for k, v in st.session_state.df.groupby("split")["label"]
                 .apply(lambda s: s.isin(LABELS).sum()).items()})

# ===================== TAB 4 =====================
with TAB4:
    st.subheader("So sánh: Uncertainty vs Random")
    st.caption("Mọi adapter được chấm lại bằng CÙNG hàm scoring của av3 trên VAL/TEST hiện tại → số liệu so sánh trực tiếp được. "
               f"Kết quả được cache trong {CACHE_ROOT}/eval_cache.")
    c1, c2 = st.columns(2)
    old_root = c1.text_input("LoRA root uncertainty", value=DEFAULT_ROOTS["uncertainty"])
    new_root = c2.text_input("LoRA root random", value=DEFAULT_ROOTS["random"])
    rounds_old, rounds_new = list_rounds(old_root), list_rounds(new_root)
    c1.write(f"Tìm thấy {len(rounds_old)} vòng: {[r for r, _ in rounds_old]}")
    c2.write(f"Tìm thấy {len(rounds_new)} vòng: {[r for r, _ in rounds_new]}")

    c3, c4, c5 = st.columns(3)
    splits_sel = c3.multiselect("Tập đánh giá", ["val", "test"], default=["val", "test"])
    add_zero = c4.checkbox("Thêm zero-shot (base, không LoRA) làm vòng 0", value=False)
    n_boot = c5.number_input("Bootstrap resamples", 200, 10000, 1000, step=100)

    def n_labeled(method: str, rnd: int, adapter: str) -> int:
        meta = os.path.join(adapter, "av3_train_meta.json") if adapter else ""
        if meta and os.path.exists(meta):
            with open(meta, encoding="utf-8") as f:
                return int(json.load(f).get("train_size", 0))
        return 0 if rnd == 0 else int(seed_train_n) + (rnd - 1) * int(topk)  # ước tính cho av2

    if st.button("🚀 Chạy so sánh"):
        df = st.session_state.df
        if df.empty:
            st.error("Load master CSV (Tab 1) để có VAL/TEST.")
        elif not rounds_old and not rounds_new:
            st.error("Không tìm thấy adapter nào.")
        else:
            jobs = []
            if add_zero:
                jobs.append(("zero-shot", 0, ""))
            jobs += [("uncertainty", r, p) for r, p in rounds_old]
            jobs += [("random", r, p) for r, p in rounds_new]
            results, ph = [], st.empty()
            try:
                for sp in splits_sel:
                    ev_df = labeled(df, sp)
                    if ev_df.empty:
                        st.warning(f"{sp.upper()} rỗng."); continue
                    for method, rnd, adapter in jobs:
                        with ph.container():
                            res = evaluate_adapter(adapter, ev_df, sp, cfg, CACHE_ROOT, label=f"{method} r{rnd} {sp.upper()}")
                        results.append({"method": method, "round": rnd, "split": sp,
                                        "n_labeled": n_labeled(method, rnd, adapter), "adapter": adapter or "(base)",
                                        **res["metrics"], "_y_true": res["y_true"], "_y_pred": res["y_pred"]})
                ph.empty()
                st.session_state.compare = results
                _log_event("compare_done", jobs=len(results))
            except Exception as e:
                st.error(f"Lỗi khi đánh giá: {e}")

    if st.session_state.get("compare"):
        res_df = pd.DataFrame(st.session_state.compare)
        pub = res_df[[c for c in res_df.columns if not c.startswith("_")]]
        st.markdown("#### Bảng kết quả")
        st.dataframe(pub.sort_values(["split", "method", "round"]), use_container_width=True)
        st.download_button("⬇️ Tải bảng so sánh (CSV)", pub.to_csv(index=False).encode("utf-8-sig"),
                           file_name="compare_uncertainty_vs_random.csv", mime="text/csv")

        for sp in sorted(res_df["split"].unique()):
            sub = res_df[res_df["split"] == sp]
            st.markdown(f"### {sp.upper()}")
            m1, m2 = st.columns(2)
            with m1:
                st.caption("Macro-F1 theo vòng")
                st.line_chart(sub.pivot_table(index="round", columns="method", values="macro_f1"))
            with m2:
                st.caption("Accuracy theo vòng")
                st.line_chart(sub.pivot_table(index="round", columns="method", values="acc"))

            a = sub[sub["method"] == "uncertainty"].set_index("round")
            b = sub[sub["method"] == "random"].set_index("round")
            common = sorted(set(a.index) & set(b.index))
            if not common:
                st.info("Chưa có vòng chung giữa 2 phương pháp để so sánh cặp.")
                continue

            # Tóm tắt: trung bình qua các vòng chung (≈ diện tích dưới learning curve), vòng cuối, số vòng thắng
            last = common[-1]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Mean macro-F1 – uncertainty", f"{a.loc[common, 'macro_f1'].mean():.4f}")
            s2.metric("Mean macro-F1 – random", f"{b.loc[common, 'macro_f1'].mean():.4f}",
                      delta=f"{b.loc[common, 'macro_f1'].mean() - a.loc[common, 'macro_f1'].mean():+.4f}")
            s3.metric(f"Vòng {last}: uncertainty − random",
                      f"{a.loc[last, 'macro_f1'] - b.loc[last, 'macro_f1']:+.4f}")
            s4.metric("Số vòng uncertainty > random",
                      f"{int((a.loc[common, 'macro_f1'] > b.loc[common, 'macro_f1']).sum())}/{len(common)}")

            st.caption("Paired bootstrap trên cùng tập câu: Δ = macro-F1(uncertainty) − macro-F1(random). "
                       "CI 95% không chứa 0 / p < 0.05 → khác biệt có ý nghĩa.")
            boot_rows = []
            for r in common:
                ra, rb = a.loc[r], b.loc[r]
                bt = paired_bootstrap(ra["_y_true"], ra["_y_pred"], rb["_y_pred"], n_boot=int(n_boot), seed=r)
                boot_rows.append({"round": r, "f1_uncertainty": ra["macro_f1"], "f1_random": rb["macro_f1"], **bt,
                                  "significant": bt["p_value"] < 0.05})
            st.dataframe(pd.DataFrame(boot_rows), use_container_width=True)

            per_cls = sub[sub["round"] == last][["method"] + [f"f1_{l}" for l in LABELS]].set_index("method")
            st.caption(f"F1 từng lớp ở vòng {last}")
            st.dataframe(per_cls, use_container_width=True)

    with st.expander("(Tuỳ chọn) Xem số liệu av2 cũ (Qwen3-14B) đã log – chỉ tham khảo"):
        st.caption("Dán/tải JSON 'Lịch sử vòng' từ av2 (list các {round, val_macro_f1, ...}). "
                   "Lưu ý: số liệu này tính bằng scoring cũ nên chỉ để tham khảo.")
        lg = st.file_uploader("round_log av2 (.json)", type=["json"], key="_av2log")
        if lg is not None:
            try:
                old_log = pd.DataFrame(json.load(lg))
                st.dataframe(old_log, use_container_width=True)
                if "val_macro_f1" in old_log.columns and st.session_state.round_log:
                    new_log = pd.DataFrame(st.session_state.round_log)
                    merged = pd.DataFrame({
                        "uncertainty (av2, logged)": old_log.groupby("round")["val_macro_f1"].last(),
                        f"{strategy} (av3)": new_log.set_index("round").get("val_macro_f1"),
                    })
                    st.line_chart(merged)
            except Exception as e:
                st.error(f"JSON lỗi: {e}")

# ===================== TAB 5 =====================
with TAB5:
    st.subheader("Log – tiến trình & sự kiện")
    if st.session_state.score_log:
        df_log = pd.DataFrame(st.session_state.score_log)
        df_log["time"] = pd.to_datetime(df_log["ts"], unit="s")
        st.dataframe(df_log[["time", "msg"] + [c for c in df_log.columns if c not in ("ts", "msg", "time")]],
                     use_container_width=True, height=420)
        st.download_button("⬇️ Tải log (.json)",
                           json.dumps(st.session_state.score_log, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                           file_name="av3_log.json", mime="application/json")
    else:
        st.info("Chưa có log.")
