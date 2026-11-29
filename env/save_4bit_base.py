"""(Chỉ cần khi dùng 4-bit. Qwen3-4B bf16 trên 5090 KHÔNG cần script này.)
Lưu sẵn base dạng 4-bit NF4 (cùng cấu hình bnb với av3) -> mỗi lần load chỉ đọc ~10GB thay vì ~30GB.

python env/save_4bit_base.py --src Qwen3-4B --dst Qwen3-4B-nf4
Sau đó trong av3 đặt "Base model" = Qwen3-4B-nf4 (app tự nhận diện, không quantize lại).
Quantize NF4 là tất định -> trọng số giống hệt khi quantize lúc load, kết quả không đổi.
"""
import argparse, glob, os, shutil
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="Qwen3-4B")
ap.add_argument("--dst", default="Qwen3-4B-nf4")
a = ap.parse_args()

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                         bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
try:
    model = AutoModelForCausalLM.from_pretrained(a.src, device_map="auto", dtype=torch.bfloat16, quantization_config=bnb)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(a.src, device_map="auto", torch_dtype=torch.bfloat16, quantization_config=bnb)
model.save_pretrained(a.dst, safe_serialization=True)
# copy nguyên file tokenizer gốc (vocab.json, merges.txt, tokenizer*.json) -> slow/fast tokenizer đều load giống bản gốc
for f in ["vocab.json", "merges.txt", "generation_config.json"] + [os.path.basename(x) for x in glob.glob(os.path.join(a.src, "tokenizer*"))]:
    if os.path.exists(os.path.join(a.src, f)):
        shutil.copy2(os.path.join(a.src, f), os.path.join(a.dst, f))
print(f"Saved 4-bit base -> {a.dst}")
