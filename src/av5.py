#!/usr/bin/env python3
"""
av5 – CLI Active Learning bằng UNCERTAINTY SAMPLING, cùng quy trình với av4 (random sampling).

Dùng lại nguyên code train / eval / merge / export của av4.py; CHỈ KHÁC bước chọn mẫu:
  av4: bốc ngẫu nhiên K câu từ POOL
  av5: chấm toàn bộ POOL bằng adapter vòng hiện tại, uncert = 1 - max(pE,pS,pG,pN),
       lấy K câu (mặc định 100) có uncert cao nhất (cùng công thức av2/av3)

  python src/av5.py init  --data data/esg_master.csv   # 1 lần
  python src/av5.py round                               # train -> eval -> chọn 100 câu kém chắc chắn nhất
  #   điền cột label (E/S/G/N) trong qwen3_4b_lora_uncertainty/selections/round_XX_selected.csv
  python src/av5.py merge                               # gộp nhãn vào TRAIN, sang vòng mới
  ... lặp round / merge đến vòng 8 ...
  python src/av5.py status                              # tiến độ + bảng F1 từng vòng

Kết quả (cùng định dạng av4, thư mục riêng nên không đụng kết quả random):
  qwen3_4b_lora_uncertainty/results.csv
  qwen3_4b_lora_uncertainty/predictions/round_XX_<split>.csv
  qwen3_4b_lora_uncertainty/selections/round_XX_pool_scores.csv   # điểm uncert của cả POOL

Để so sánh công bằng với lần chạy random (nên làm trước lệnh round đầu tiên):
  1) Dùng chung adapter vòng 1 (cùng 500 câu train; khởi tạo LoRA không cố định seed nên train lại sẽ lệch nhẹ):
       cp -r <adapter random>/round_01 qwen3_4b_lora_uncertainty/round_01
  2) Dùng chung nhãn đã gán, để câu trùng nhau có cùng nhãn:
       python src/av5.py add-labels results/random_qwen3-4b_k100/label_bank.csv

Batch mặc định theo đúng lần chạy random: vòng 1-2 là 10x2, từ vòng 3 là 5x4 (effective batch luôn = 20).
"""
import argparse
import os
import time

import pandas as pd

import av4

METHOD = "uncertainty"
DEFAULT_ROOT = "qwen3_4b_lora_uncertainty"
EFFECTIVE_BATCH = 20

_av4_die = av4.die
_av4_do_train = av4.do_train


def die(msg: str):
    _av4_die(msg.replace("av4.py", "av5.py"))


def scores_path(root: str, round_no: int) -> str:
    return os.path.join(root, "selections", f"round_{int(round_no):02d}_pool_scores.csv")


def do_train(a, cfg, root, df, round_no) -> bool:
    """Như av4, chỉ điền batch/grad_accum khi người dùng không chỉ định."""
    if a.batch is None and a.grad_accum is None:
        a.batch = 10 if int(round_no) <= 2 else 5
    given = a.batch or a.grad_accum
    if a.batch is None or a.grad_accum is None:
        if EFFECTIVE_BATCH % given:
            die(f"Không chia được effective batch {EFFECTIVE_BATCH} cho {given}. Chỉ định cả --batch và --grad-accum.")
        a.batch = a.batch or EFFECTIVE_BATCH // given
        a.grad_accum = a.grad_accum or EFFECTIVE_BATCH // given
    return _av4_do_train(a, cfg, root, df, round_no)


def score_uncert(pool: pd.DataFrame) -> pd.Series:
    """Điểm kém chắc chắn, càng cao càng được chọn trước. av6 thay hàm này bằng entropy."""
    return 1.0 - pool["pred_conf"].astype(float)


def do_select(a, cfg, root, df, round_no) -> str:
    sel = av4.selection_path(root, round_no)
    if os.path.exists(sel) and not a.force_select:
        av4.log(f"Đã có mẫu vòng {round_no} -> dùng lại (thêm --force-select để chọn lại)", file=sel)
        return sel
    adapter = av4.adapter_dir(root, round_no)
    if not av4.has_adapter(adapter):
        die(f"Chưa có adapter {adapter}. Uncertainty cần model vòng này để chấm POOL: chạy train trước.")
    pool = av4.unlabeled_pool(df)
    if pool.empty:
        die("POOL không còn câu chưa gán nhãn.")

    rows = av4.score_texts(pool["sentence"].astype(str).tolist(), cfg, adapter, desc=f"POOL r{round_no}")
    pool = pool.drop(columns=[c for c in av4.PRED_COLS if c in pool.columns]).join(pd.DataFrame(rows, index=pool.index))
    pool["uncert"] = score_uncert(pool)
    pool = pool.sort_values(["uncert", "rid"], ascending=[False, True], kind="stable")

    os.makedirs(os.path.dirname(sel), exist_ok=True)
    pool[["rid"] + av4.PRED_COLS + ["uncert"]].to_csv(scores_path(root, round_no), index=False, encoding="utf-8-sig")

    picked = pool.head(int(a.k))
    # File gán nhãn không chứa dự đoán của model, để người gán nhãn không bị ảnh hưởng.
    cands = picked[["rid", "report", "page", "sentence"]].copy()
    oracle = av4.load_bank()
    for path in a.oracle or []:
        inc = av4.read_label_csv(path)
        oracle.update(dict(zip(inc["rid"], inc["label"])))
    cands["label"] = [oracle.get(r, "") for r in cands["rid"]]
    cands.to_csv(sel, index=False, encoding="utf-8-sig")
    av4.log(f"Đã chọn {len(cands)} câu kém chắc chắn nhất", pool=len(pool),
            uncert=f"{picked['uncert'].min():.4f}..{picked['uncert'].max():.4f}",
            prefilled=int((cands["label"] != "").sum()), file=sel)
    return sel


def _label_hint(a, sel):
    print(f"\n👉 Điền cột 'label' (E/S/G/N) trong:\n   {sel}\n"
          f"   rồi chạy:  python src/av5.py merge" + (f" --root {a.root}" if a.root else "") + "\n")


def cmd_round(a):
    root = av4._root(a)
    df, round_no, round_log = av4.load_state(root)
    av4.log(f"=== Vòng {round_no} ({METHOD}, K={a.k}) ===", root=root)
    do_train(a, a, root, df, round_no)
    round_log = av4.do_eval(a, a, root, df, round_no, round_log)
    av4.save_state(root, df, round_no, round_log)
    sel = do_select(a, a, root, df, round_no)
    av4._print_status(root, df, round_no, round_log)
    _label_hint(a, sel)


def cmd_export(a):
    a.out = a.out or os.path.join("exports", f"av5_results_{time.strftime('%Y%m%d_%H%M%S')}.tar.gz")
    av4.cmd_export(a)


# Các lệnh của av4 tra những tên này lúc chạy -> thay ở đây là đủ.
av4.METHOD = METHOD
av4.DEFAULT_ROOT = DEFAULT_ROOT
av4.die = die
av4.do_train = do_train
av4.do_select = do_select
av4._label_hint = _label_hint


def build_parser() -> argparse.ArgumentParser:
    p = av4.build_parser()
    p.description, p.epilog = "av5 – CLI Active Learning uncertainty sampling", __doc__
    sub = next(x for x in p._actions if isinstance(x, argparse._SubParsersAction))
    for c in sub._choices_actions:
        if c.dest == "select":
            c.help = "chấm POOL, chọn K câu kém chắc chắn nhất"
    for name, s in sub.choices.items():
        for act in s._actions:
            if act.dest == "k":
                act.help = f"số câu kém chắc chắn nhất chọn mỗi vòng (mặc định {av4.DEFAULT_K})"
            elif act.dest == "seed":
                act.help = "không ảnh hưởng tới uncertainty (chỉ ghi vào metadata)"
        if name in ("train", "round"):
            s.set_defaults(batch=None, grad_accum=None)
    sub.choices["round"].set_defaults(fn=cmd_round)
    sub.choices["export"].set_defaults(fn=cmd_export)
    return p


def main():
    a = build_parser().parse_args()
    av4._LOG_FILE = os.path.join(getattr(a, "root", None) or DEFAULT_ROOT, "av5_log.jsonl") if hasattr(a, "root") \
        else os.path.join(av4.CACHE_ROOT, "av5_log.jsonl")
    a.fn(a)


if __name__ == "__main__":
    main()
