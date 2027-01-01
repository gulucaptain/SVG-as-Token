"""Unlimited-SVG for LoRA fine-tuning: loading, inputs, loss.

Inputs are those of inference: the photo padded to a gray 2048 square, global view only (1057 image tokens), prompt
"<image> SVG:", then the target draft + eos. Loss on the target only.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from svgtoken.config import UNLIMITED_SVG
from svgtoken.encoder import lora
from svgtoken.svg.preprocess import CANVAS, PAD_COLOR

EOS, IMG_TOK, N_IMG = 1, 128815, 1057
TARGETS = (r"^model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
           r"^model\.layers\.\d+\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)$",
           r"^model\.layers\.0\.mlp\.(gate_proj|up_proj|down_proj)$")
VISION = (r"^model\.vision_model\.transformer\.layers\.\d+\.(self_attn\.(qkv_proj|out_proj)|mlp\.(fc1|fc2))$",
          r"^model\.projector\.layers$")


def load_model(device):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    path = snapshot_download(UNLIMITED_SVG)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        path, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation="eager",
        low_cpu_mem_usage=False, state_dict=load_file(next(Path(path).glob("model*.safetensors"))))
    sys.modules[type(model).__module__].print = lambda *a, **k: None  # it prints image shapes on every forward
    return model.to(device), tok


def use_sdpa(model):
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaSdpaAttention
    for layer in model.model.layers:
        if type(layer.self_attn) is LlamaAttention:
            layer.self_attn.__class__ = LlamaSdpaAttention


def _clip_forward(self, hidden_states):  # the model's own loop, with one checkpoint per layer when training
    for layer in self.layers:
        if torch.is_grad_enabled():
            hidden_states = torch.utils.checkpoint.checkpoint(layer, hidden_states, use_reentrant=False)
        else:
            hidden_states = layer(hidden_states)
    return hidden_states


def prepare(device, rank: int, vision_rank: int = 0):
    """Frozen model + LoRA on attention, shared experts and the dense first layer (alpha = rank); vision_rank > 0: also on
    CLIP-L and the projector. SAM and the routed experts stay frozen."""
    model, tok = load_model(device)
    use_sdpa(model)
    lora.inject(model, rank, rank, TARGETS)
    if vision_rank:
        lora.inject(model, vision_rank, vision_rank, VISION)
        tr = model.model.vision_model.transformer
        tr.forward = types.MethodType(_clip_forward, tr)
        model.vision_grad = True
    for p in lora.lora_parameters(model):  # the second inject() froze the first LoRA
        p.requires_grad_(True)
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model, tok


def prefix(tok) -> list[int]:
    pre = [0] + [IMG_TOK] * N_IMG + tok.encode(" SVG:", add_special_tokens=False)
    assert pre[-2:] == [125430, 28], pre[-2:]
    return pre


def load_image(path) -> torch.Tensor:
    im = Image.open(path)
    im.draft("RGB", (CANVAS, CANVAS))  # JPEG: decode at a reduced scale that is still >= the canvas
    im = ImageOps.pad(im.convert("RGB"), (CANVAS, CANVAS), method=Image.Resampling.BICUBIC, color=PAD_COLOR)
    t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
    return ((t - 0.5) / 0.5).to(torch.bfloat16)


def collate(batch, pre):
    """[(image, target ids)] -> ids, labels, image-token mask, images. Right padding; pads are never predicted."""
    B, L = len(batch), len(pre) + max(len(ids) for _, ids in batch)
    ids = torch.full((B, L), EOS, dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    for b, (_, t) in enumerate(batch):
        ids[b, :len(pre) + len(t)] = torch.tensor(pre + t)
        labels[b, len(pre):len(pre) + len(t)] = torch.tensor(t)
    mask = torch.zeros((B, L), dtype=torch.bool)
    mask[:, 1:1 + N_IMG] = True
    return ids, labels, mask, torch.stack([im for im, _ in batch])


def image_embeds(m, imgs):
    """Image features as the model builds them (it runs them under no_grad), with gradients through CLIP-L and the
    projector. SAM stays under no_grad, one image at a time: it sees 16384 tokens per image with global attention."""
    with torch.no_grad():
        f1 = torch.cat([m.sam_model(imgs[b:b + 1]) for b in range(len(imgs))])
    f2 = m.vision_model(imgs, f1)
    f = m.projector(torch.cat((f2[:, 1:], f1.flatten(2).permute(0, 2, 1)), dim=-1))
    B, hw, n = f.shape
    h = int(hw ** 0.5)
    f = torch.cat([f.view(B, h, h, n), m.image_newline.to(f.dtype).expand(B, h, 1, n)], dim=2).reshape(B, -1, n)
    return torch.cat([f, m.view_seperator.to(f.dtype).expand(B, 1, n)], dim=1)


def forward_loss(model, ids, labels, mask, imgs, chunk: int = 4096):
    """-> (summed cross-entropy of the target tokens, their number)"""
    if getattr(model, "vision_grad", False):
        m = model.model
        emb = m.get_input_embeddings()(ids)
        img = image_embeds(m, imgs)
        assert img.shape[1] == N_IMG, img.shape
        emb = emb.masked_scatter(mask.unsqueeze(-1), img.to(emb.dtype))
        out = type(m).__mro__[1].forward(m, input_ids=None, inputs_embeds=emb, use_cache=False, return_dict=True)
    else:
        images = [(torch.zeros(1, device=ids.device, dtype=imgs.dtype), imgs[b:b + 1]) for b in range(len(imgs))]
        out = model.model(input_ids=ids, images=images, images_seq_mask=mask, use_cache=False, return_dict=True,
                          images_spatial_crop=torch.ones((len(ids), 2), dtype=torch.long))
    h, lab = out.last_hidden_state[:, :-1], labels[:, 1:]
    keep = lab != -100
    h, y = h[keep], lab[keep]
    total = h.new_zeros((), dtype=torch.float32)

    def piece(x, t):
        return F.cross_entropy(model.lm_head(x).float(), t, reduction="sum")

    for s in range(0, len(y), chunk):
        total = total + torch.utils.checkpoint.checkpoint(piece, h[s:s + chunk], y[s:s + chunk], use_reentrant=False)
    return total, len(y)
