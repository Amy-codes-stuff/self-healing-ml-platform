"""Convert the trained DistilBERT to ONNX, then shrink its weights to INT8."""
import shutil
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SOURCE = Path("models/distilbert")
OUT = Path("models/distilbert-onnx")


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(SOURCE).eval()
    tokenizer = AutoTokenizer.from_pretrained(SOURCE)
    sample = tokenizer(["Where is my card?", "I was charged twice for one payment"],
                       padding=True, return_tensors="pt")
    batch, tokens = torch.export.Dim("batch", min=1), torch.export.Dim("tokens", min=2, max=512)
    shape = {0: batch, 1: tokens}
    torch.onnx.export(
        Logits(model).eval(), (sample["input_ids"], sample["attention_mask"]), OUT / "fp32.onnx",
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_shapes={"input_ids": shape, "attention_mask": shape},
        dynamo=True, external_data=False,
    )
    onnx.checker.check_model(str(OUT / "fp32.onnx"))
    # 7-bit weights: full 8-bit ones overflow, and give wrong answers, on CPUs without VNNI.
    quantize_dynamic(OUT / "fp32.onnx", OUT / "int8.onnx",
                     weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    for name in ("config.json", "tokenizer.json"):
        shutil.copy(SOURCE / name, OUT / name)
    for path in sorted(OUT.glob("*.onnx")):
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
