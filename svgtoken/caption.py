"""One-sentence photo captions for <desc> (Qwen2.5-VL-7B)."""
from __future__ import annotations

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
ASK = "Describe this photo in one sentence of at most 40 words: the main objects, the setting and the lighting."


class Captioner:
    def __init__(self, model: str = MODEL):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
        self.proc = AutoProcessor.from_pretrained(model)
        self.proc.tokenizer.padding_side = "left"

    def __call__(self, paths) -> list[str]:
        import torch
        from PIL import Image
        imgs = []
        for p in paths:
            im = Image.open(p).convert("RGB")
            im.thumbnail((448, 448))
            imgs.append(im)
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ASK}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[text] * len(imgs), images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = self.model.generate(**enc, max_new_tokens=70, do_sample=False)
        return [c.strip() for c in self.proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
