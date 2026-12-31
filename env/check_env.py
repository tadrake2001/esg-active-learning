"""Kiểm tra môi trường cho src/av3.py (RTX 5090 / Blackwell).

python env/check_env.py                       # kiểm tra thư viện + GPU + kernel 4-bit
python env/check_env.py --model Qwen3-4B      # + kiểm tra file model đã tải đủ
python env/check_env.py --model Qwen3-4B --load        # + load bf16, đo thời gian load, VRAM, tốc độ forward
python env/check_env.py --model Qwen3-4B --load --4bit # + như trên nhưng 4-bit
"""
import argparse, importlib, os, shutil, subprocess, sys, time

OK, WARN, FAIL = "✅", "⚠️ ", "❌"
problems = []


def line(sym, msg):
    print(f"{sym} {msg}")
    if sym == FAIL:
        problems.append(msg)


def ver(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "?")
    except Exception as e:
        return None if isinstance(e, ImportError) else f"lỗi import: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--cuda", default="cu132", help="tag wheel torch mong đợi, vd. cu132 -> CUDA 13.2")
    a = ap.parse_args()

    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        line(FAIL, "Cần Python >= 3.9")

    # ---- Driver
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                       "--format=csv,noheader"], text=True).strip()
        print(f"GPU: {out}")
        drv = int(out.split(",")[1].strip().split(".")[0])
        rec = 580 if a.cuda == "cu130" else 595
        line(OK if drv >= rec else (WARN if drv >= 580 else FAIL),
             f"Driver {drv} ({a.cuda}: khuyến nghị >= {rec}; tối thiểu 580 cho CUDA 13.x)")
    except Exception as e:
        line(FAIL, f"Không chạy được nvidia-smi: {e}")

    # ---- Thư viện
    import_names = {"torch": "torch", "transformers": "transformers", "accelerate": "accelerate", "peft": "peft",
                    "trl": "trl", "bitsandbytes": "bitsandbytes", "datasets": "datasets", "streamlit": "streamlit",
                    "pandas": "pandas", "numpy": "numpy", "liger_kernel": "liger_kernel (tuỳ chọn)",
                    "flash_attn": "flash_attn (tuỳ chọn, không cần)"}
    vers = {}
    for mod, label in import_names.items():
        v = ver(mod)
        vers[mod] = v
        optional = "tuỳ chọn" in label
        line(OK if v and not str(v).startswith("lỗi") else (WARN if optional else FAIL), f"{label}: {v or 'chưa cài'}")

    from packaging import version as V
    tv = vers.get("transformers")
    if tv and not str(tv).startswith("lỗi"):
        if V.parse(tv) < V.parse("4.51"):
            line(FAIL, "transformers < 4.51 không có Qwen3")
        elif V.parse(tv).major >= 5:
            line(WARN, "transformers v5: av3 đã thêm tương thích nhưng chưa test; khuyên dùng 4.56–4.x")
    bv = vers.get("bitsandbytes")
    if bv and not str(bv).startswith("lỗi") and V.parse(bv) < V.parse("0.45.3"):
        line(FAIL, "bitsandbytes < 0.45.3 không có kernel sm_120")

    # ---- Torch + CUDA
    import torch
    if not torch.cuda.is_available():
        line(FAIL, "torch.cuda.is_available() = False")
        return finish()
    cap = torch.cuda.get_device_capability(0)
    arch = torch.cuda.get_arch_list()
    print(f"torch CUDA {torch.version.cuda}, device {torch.cuda.get_device_name(0)}, capability sm_{cap[0]}{cap[1]}")
    tag = a.cuda.replace("cu", "")
    want = f"{tag[:-1]}.{tag[-1]}" if tag.isdigit() and len(tag) >= 3 else ""
    if want:
        got = str(torch.version.cuda or "")
        line(OK if got.startswith(want) else WARN, f"torch build CUDA {got} (mong đợi {want} từ --cuda {a.cuda})")
    need = f"sm_{cap[0]}{cap[1]}"
    line(OK if need in arch else FAIL, f"Wheel torch có kernel {need}: {need in arch} (arch list: {arch})")
    line(OK if torch.cuda.is_bf16_supported() else FAIL, "bf16 support")

    try:
        q = torch.randn(4, 8, 256, 128, device="cuda", dtype=torch.bfloat16)
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.cuda.synchronize()
        line(OK, "SDPA attention chạy được")
    except Exception as e:
        line(FAIL, f"SDPA lỗi: {e}")

    try:
        import bitsandbytes as bnb
        lin = bnb.nn.Linear4bit(1024, 1024, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
        x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        lin(x).sum().backward()
        torch.cuda.synchronize()
        line(OK, "bitsandbytes 4-bit NF4 forward/backward trên GPU")
        opt = bnb.optim.PagedAdamW8bit([torch.nn.Parameter(torch.randn(4096, device="cuda"))])
        opt.param_groups[0]["params"][0].grad = torch.randn(4096, device="cuda")
        opt.step()
        line(OK, "paged_adamw_8bit chạy được")
    except Exception as e:
        # bf16 (mặc định av3) không dùng bitsandbytes -> chỉ cảnh báo
        line(WARN, f"bitsandbytes lỗi – chỉ cần khi bật 4-bit. Nếu báo thiếu libbitsandbytes_cuda132: "
                   f"thử BNB_CUDA_VERSION=130 hoặc nâng bitsandbytes: {e}")

    # ---- Đĩa
    free_gb = shutil.disk_usage(".").free / 1e9
    line(OK if free_gb > 40 else WARN, f"Ổ đĩa trống {free_gb:.0f} GB (Qwen3-4B ~8GB + checkpoint mỗi epoch/vòng)")

    # ---- Model files
    if a.model:
        if not os.path.isdir(a.model):
            line(FAIL, f"Không thấy thư mục model {a.model}")
        else:
            st_files = [f for f in os.listdir(a.model) if f.endswith(".safetensors")]
            small = [f for f in st_files if os.path.getsize(os.path.join(a.model, f)) < 10_000_000]
            total = sum(os.path.getsize(os.path.join(a.model, f)) for f in st_files) / 1e9
            if not st_files:
                line(FAIL, "Không có file .safetensors")
            elif small:
                line(FAIL, f"File quá nhỏ (con trỏ git-lfs?): {small} → tải lại bằng `hf download`")
            else:
                line(OK, f"{len(st_files)} file safetensors, tổng {total:.1f} GB")

    if a.model and a.load:
        load_test(a.model, a.four_bit)
    finish()


def load_test(path, four_bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import json
    with open(os.path.join(path, "config.json")) as f:
        preq = "quantization_config" in json.load(f)
    bnb = None if (preq or not four_bit) else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                               bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", dtype=torch.bfloat16,
                                                     quantization_config=bnb, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", torch_dtype=torch.bfloat16,
                                                     quantization_config=bnb, attn_implementation="sdpa")
    tok = AutoTokenizer.from_pretrained(path)
    mode = "4-bit (pre-quantized)" if preq else ("4-bit" if four_bit else "bf16")
    line(OK, f"Load {mode} mất {time.time() - t0:.0f}s, "
             f"VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    tok.padding_side = "left"
    prompts = ["Bạn là bộ phân loại ESG. Câu: Công ty giảm 20% lượng phát thải CO2 trong năm 2024.\nNhãn:"] * 64
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.inference_mode():
        model(**enc, use_cache=False)  # warmup
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3):
            model(**enc, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize()
    dt = (time.time() - t0) / 3
    line(OK, f"Scoring forward: {64 / dt:.0f} câu/s (batch 64), peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


def finish():
    print()
    if problems:
        print(f"{FAIL} {len(problems)} vấn đề:")
        for p in problems:
            print("   -", p)
        sys.exit(1)
    print(f"{OK} Môi trường sẵn sàng cho av3.")


if __name__ == "__main__":
    main()
