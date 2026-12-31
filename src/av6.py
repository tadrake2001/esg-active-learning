#!/usr/bin/env python3
"""
av6 – CLI Active Learning theo đúng cách chọn mẫu trong bản thảo (mục 3.3 và 4.3.2).

Dùng lại train / eval / merge / export của av4 và phần chấm POOL của av5; CHỈ KHÁC cách chọn mẫu:
  - Điểm chọn: Shannon entropy H(x) = -sum p(y|x) ln p(y|x) trên 4 lớp E/S/G/N, lấy các câu entropy cao nhất.
  - Số câu giảm dần: vòng 1-2: 150, vòng 3-4: 100, vòng 5-8: 50.
    Vòng 8 là vòng cuối nên không chọn thêm: tổng gán nhãn thêm 650 câu, tổng nhãn 1150.
  - Mỗi vòng chỉ chấm VAL. TEST chấm một lần cho vòng có VAL macro-F1 cao nhất (lệnh final).

  python src/av6.py init --data data/esg_master_15000.csv   # 1 lần
  python src/av6.py round                                    # train -> eval VAL -> chọn mẫu theo entropy
  #   điền cột label (E/S/G/N) trong qwen3_4b_lora_entropy/selections/round_XX_selected.csv
  python src/av6.py merge                                    # gộp nhãn vào TRAIN, sang vòng mới
  ... lặp round / merge đến vòng 8 ...
  python src/av6.py select && python src/av6.py merge        # (tuỳ chọn) chạy tiếp sau vòng 8, rồi round --t-max 20
  python src/av6.py final                                    # chấm TEST cho vòng tốt nhất theo VAL
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import av4
import av5

METHOD = "entropy_decremental"
DEFAULT_ROOT = "qwen3_4b_lora_entropy"
K_SCHEDULE = {1: 150, 2: 150, 3: 100, 4: 100, 5: 50, 6: 50, 7: 50, 8: 50}
T_MAX = 8
P_COLS = ["pred_pE", "pred_pS", "pred_pG", "pred_pN"]


def die(msg: str):
    av5._av4_die(msg.replace("av4.py", "av6.py").replace("av5.py", "av6.py"))


def entropy(pool: pd.DataFrame) -> pd.Series:
    p = pool[P_COLS].astype(float).to_numpy()
    p = p / p.sum(axis=1, keepdims=True)
    logp = np.log(np.where(p > 0, p, 1.0))          # 0 * ln 0 = 0
    return pd.Series(-(p * logp).sum(axis=1), index=pool.index)


def batch_size(round_no: int) -> int:
    return K_SCHEDULE.get(int(round_no), K_SCHEDULE[T_MAX])     # sau vòng 8 giữ 50 câu/vòng


def _label_hint(a, sel):
    print(f"\n👉 Điền cột 'label' (E/S/G/N) trong:\n   {sel}\n"
          f"   rồi chạy:  python src/av6.py merge" + (f" --root {a.root}" if a.root else "") + "\n")


def cmd_round(a):
    root = av4._root(a)
    df, round_no, round_log = av4.load_state(root)
    a.k = batch_size(round_no)
    av4.log(f"=== Vòng {round_no} ({METHOD}, K={a.k}) ===", root=root)
    av5.do_train(a, a, root, df, round_no)
    round_log = av4.do_eval(a, a, root, df, round_no, round_log)
    av4.save_state(root, df, round_no, round_log)
    if round_no >= a.t_max:
        av4.log(f"Đã đủ {a.t_max} vòng, không chọn thêm mẫu. Chạy tiếp: python src/av6.py final")
        av4._print_status(root, df, round_no, round_log)
        return
    sel = av5.do_select(a, a, root, df, round_no)
    av4._print_status(root, df, round_no, round_log)
    _label_hint(a, sel)


def cmd_select(a):
    root = av4._root(a)
    df, round_no, _ = av4.load_state(root)
    a.k = batch_size(round_no)
    _label_hint(a, av5.do_select(a, a, root, df, round_no))


def cmd_final(a):
    """Chọn vòng có VAL macro-F1 cao nhất, chấm TEST đúng một vòng đó."""
    root = av4._root(a)
    df, _, round_log = av4.load_state(root)
    done = [e for e in round_log if "val_macro_f1" in e]
    if not done:
        die("Chưa có điểm VAL nào. Chạy round trước.")
    best = max(done, key=lambda e: e["val_macro_f1"])
    r = int(best["round"])
    test = av4.labeled(df, "test")
    res = av4.evaluate_adapter(av4.adapter_dir(root, r), test, "test", a, desc=f"TEST r{r}")
    pred = pd.DataFrame({"rid": res["rids"], "label": res["y_true"], "pred": res["y_pred"]})
    pred.to_csv(os.path.join(root, "final_test_predictions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(root, "final_test.json"), "w", encoding="utf-8") as f:
        json.dump({"best_round": r, "val_macro_f1": best["val_macro_f1"], "test": res["metrics"]},
                  f, ensure_ascii=False, indent=1)
    av4.log(f"TEST vòng {r} (VAL cao nhất)", n=len(test), macro_f1=f"{res['metrics']['macro_f1']:.4f}",
            acc=f"{res['metrics']['acc']:.4f}")


def cmd_export(a):
    a.out = a.out or os.path.join("exports", f"av6_results_{time.strftime('%Y%m%d_%H%M%S')}.tar.gz")
    av4.cmd_export(a)


# av4 và av5 tra những tên này lúc chạy -> thay ở đây là đủ.
av5.score_uncert = entropy
av4.METHOD = av5.METHOD = METHOD
av4.DEFAULT_ROOT = av5.DEFAULT_ROOT = DEFAULT_ROOT
av4.die = av5.die = die
av4._label_hint = av5._label_hint = _label_hint


def build_parser() -> argparse.ArgumentParser:
    p = av5.build_parser()
    p.description, p.epilog = "av6 – CLI Active Learning theo bản thảo (entropy, K giảm dần)", __doc__
    sub = next(x for x in p._actions if isinstance(x, argparse._SubParsersAction))
    for name in ("round", "select"):
        for act in sub.choices[name]._actions:
            if act.dest == "k":
                act.help = "bị bỏ qua: số câu mỗi vòng theo lịch của bản thảo " + str(list(K_SCHEDULE.values()))
    sub.choices["round"].set_defaults(fn=cmd_round, splits=["val"])
    sub.choices["round"].add_argument("--t-max", type=int, default=T_MAX,
                                      help="vòng cuối, không chọn thêm mẫu (mặc định theo bản thảo; tăng lên để chạy tiếp)")
    sub.choices["eval"].set_defaults(splits=["val"])
    sub.choices["select"].set_defaults(fn=cmd_select)
    sub.choices["export"].set_defaults(fn=cmd_export)
    sub.add_parser("final", parents=[sub.choices["eval"]], add_help=False,
                   help="chấm TEST cho vòng có VAL macro-F1 cao nhất").set_defaults(fn=cmd_final)
    return p


def main():
    a = build_parser().parse_args()
    av4._LOG_FILE = os.path.join(getattr(a, "root", None) or DEFAULT_ROOT, "av6_log.jsonl") if hasattr(a, "root") \
        else os.path.join(av4.CACHE_ROOT, "av6_log.jsonl")
    a.fn(a)


if __name__ == "__main__":
    main()
