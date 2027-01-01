"""Checks that need no GPU and no weights (the tokenizer of Unlimited-SVG is downloaded once)."""
import json
import re

import numpy as np
import pytest
import torch
from PIL import Image

from svgtoken import draft as D
from svgtoken.config import ASSETS, shard

FEW_SHOT = sorted((ASSETS / "few_shot").glob("*.svg"))


def scene(w=640, h=480):
    """Label map, segments and photo: sky over grass, a dog and a small ball."""
    L = np.ones((h, w), np.int32)
    L[h // 2:] = 2
    yy, xx = np.mgrid[:h, :w]
    L[((xx - 200) / 90) ** 2 + ((yy - 300) / 60) ** 2 < 1] = 3
    L[(xx - 450) ** 2 + (yy - 380) ** 2 < 30 ** 2] = 4
    col = np.array([[0, 0, 0], [120, 170, 230], [60, 140, 50], [130, 80, 40], [220, 30, 30]], np.uint8)
    segs = [dict(id=1, name="sky-other-merged"), dict(id=2, name="grass-merged"), dict(id=3, name="dog"),
            dict(id=4, name="sports ball")]
    return L, segs, Image.fromarray(col[L])


def make(budget=916.0, desc="A dog & a ball on grass."):
    L, segs, photo = scene()
    return D.build(D.photo_root(*photo.size) + "</svg>", *D.regions_of(L, segs, photo), budget, desc)


def test_draft_format_and_text():
    svg, eps, n = make()
    assert (eps, n) == (3.0, 4)
    assert D.class_names(svg) == ["sky", "grass", "dog", "sports ball"]
    assert D.text_of(svg) == "A dog & a ball on grass. The scene contains: sky, grass, dog, sports ball."
    assert D.text_of(D.blank(svg)) == "A dog & a ball on grass." and "<path" not in D.blank(svg)


def test_budget_drops_the_smallest_regions():
    svg, eps, n = make(budget=235)
    assert eps == 12.0 and 0 < n < 4 and D.ntok(svg) <= 235
    assert "sports ball" not in D.class_names(svg)


def test_draft_renders_back_to_its_label_map():
    from svgtoken.svg.render import render_rgb
    _, _, photo = scene()
    diff = np.abs(render_rgb(make()[0], 640, 480).astype(int) - np.asarray(photo).astype(int)).max(2)
    assert (diff > 40).mean() < 0.02


def test_boxes():
    d = '<path color="#fff" data-sem="a" d="M10 20l30 0 0 40H12z"/>'
    assert D.to_boxes(d) == '<path color="#fff" data-sem="a" d="M10 20l30 0 0 40 -30 0z"/>'
    for f in FEW_SHOT:
        s = f.read_text()
        b = D.to_boxes(s)
        assert D.to_boxes(b) == b and D.text_of(b) == D.text_of(s) and b.count("<path") == s.count("<path")


def test_planner_prompt_and_reply():
    from svgtoken import text_to_draft as T
    assert "axis-aligned rectangle" in T.system_prompt(True) and "polygon" in T.system_prompt(False)
    s = FEW_SHOT[0].read_text()
    c = T.clean("<think>hm <svg></svg></think>Here it is:\n" + s + "\nDone.")
    assert c.startswith(T.HEAD) and D.text_of(c) == D.text_of(s)
    assert T.clean("no draft") is None and T.clean("<svg><path</svg>") is None


def test_self_check_reply():
    from svgtoken import self_check as S
    s = FEW_SHOT[0].read_text()
    assert S.parse_check("fine\nVERDICT: YES") == ("YES", "", None)
    v, prob, fix = S.parse_check(f"VERDICT: NO\nPROBLEM: two dogs, not three\n{s}")
    assert (v, prob) == ("NO", "two dogs, not three") and D.text_of(fix) == D.text_of(s)
    assert "plausible size" in S.rules(True) and "plausible outline" in S.rules(False)
    L, segs, photo = scene(512, 512)
    assert D.class_names(S.read_back(L, segs, photo)) == ["sky", "grass", "dog", "sports ball"]


def test_shape_aug_is_seeded_and_keeps_the_text():
    from svgtoken.decoder.shape_aug import ShapeAug
    aug, svg = ShapeAug(), make()[0]
    out = [aug(svg, np.random.default_rng(i)) for i in range(40)]
    assert out == [aug(svg, np.random.default_rng(i)) for i in range(40)]
    assert 0 < sum(o != svg for o in out) < 40


def test_condition():
    from svgtoken.decoder.condition import nearest_bucket, plan_crop, render_condition
    bw, bh = nearest_bucket(640, 480, 512)
    assert bw % 16 == bh % 16 == 0
    rgb, gb = render_condition(make()[0], plan_crop(640, 480, bw, bh))
    assert rgb.shape == (bh, bw, 3) and gb["ids"].shape == (bh, bw)
    assert len(np.unique(gb["ids"])) == 5 and 0 < gb["order"].min() and gb["order"].max() == 1


@pytest.fixture
def data(tmp_path):
    """Six photos with full SVGs, drafts and an index, one extra row."""
    pd = pytest.importorskip("pandas")
    svg, photo = make()[0], scene()[2]
    rows = []
    for i in range(6):
        pid = f"p{i}"
        for sub, names in (("photos", [".jpg"]), ("svgs", [".svg", ".L1.svg", ".L2.svg", ".L3.svg"]), ("drafts", [".svg"])):
            d = shard(tmp_path / sub, pid)
            d.mkdir(parents=True, exist_ok=True)
            for n in names:
                photo.save(d / (pid + n)) if n == ".jpg" else (d / (pid + n)).write_text(svg)
        rows.append(dict(id=pid, w=640, h=480, caption="a dog", split="train"))
    pd.DataFrame(rows).to_parquet(tmp_path / "index.parquet")
    p = shard(tmp_path / "photos", "p0") / "p0.jpg"
    q = shard(tmp_path / "drafts", "p0") / "p0.svg"
    pd.DataFrame([dict(id="x", w=640, h=480, caption="", split="train", photo=str(p), draft=str(q))]).to_parquet(
        tmp_path / "extra.parquet")
    return tmp_path


@pytest.mark.parametrize("regions", [None, "coarse", "plain", "blank"])
def test_dataset(data, regions):
    from svgtoken.decoder.dataset import BucketBatchSampler, PairDataset, collate
    from svgtoken.decoder.train import parts
    ds = PairDataset(data / "index.parquet", data / "photos", data / "svgs", data / "drafts", data / "extra.parquet", regions)
    assert len(ds) == 7
    b = collate([ds[(i, 512, 512, s)] for i in range(7) for s in range(4)])
    assert b["photo"].shape == (28, 3, 512, 512) and b["photo"].abs().max() <= 1
    assert set(b["level"][-4:].tolist()) == {3}
    seen = {len(torch.unique(i)) for i in b["gbuf"]["ids"]}
    assert (max(seen) == 1) == (regions == "blank")
    assert any("The scene contains" in p for p in b["prompt"])
    ps = list(parts(b, 3))
    assert torch.equal(torch.cat([p["cond"] for p in ps]), b["cond"]) and sum((p["id"] for p in ps), []) == b["id"]
    k = next(iter(BucketBatchSampler(ds.df, 512, 2)))
    assert len(k) == 2 and k[0][1:3] == k[1][1:3]


def test_compose():
    from svgtoken.compose import compose
    from svgtoken.svg.render import render_rgb
    svg = make()[0]
    full = svg.replace(' data-sem="dog"', "").replace("</g></svg>", "".join(
        f'<path color="#101010" d="M{40 + 3 * i} 90l2 0 0 2 -2 0z"/>' for i in range(40)) + "</g></svg>")
    part, tok, k, n = compose(svg, full, 0.8)
    assert 0 < k < n and tok <= 0.8 * D.ntok(full)
    whole, _, k, n = compose(svg, full, None)
    assert k == n
    assert np.abs(render_rgb(whole, 320, 240).astype(int) - render_rgb(full, 320, 240)).mean() < 3


def test_prepare_ground_truth(tmp_path):
    from svgtoken.prepare import ade_panoptic, to_raw
    sem = np.full((40, 60), 3, np.uint8)  # sky
    sem[20:] = 0
    ins = np.zeros((40, 60, 3), np.uint8)
    ins[10:30, 10:20, 0], ins[10:30, 10:20, 1] = 1, 1  # first object class
    L, segs = ade_panoptic(sem, ins)
    first = json.loads((ASSETS / "ade_instance_to_semantic.json").read_text())["0"]
    names = {c["id"]: c["name"] for c in json.loads((ASSETS / "categories_ade.json").read_text())}
    assert [s["name"] for s in segs] == ["sky", names[first]] and (L == 2).sum() == 200
    raw = to_raw(make()[0])
    assert raw.startswith("<svg") and 'viewBox="0 0 1024 1024"' in raw and raw.count("<svg") == 1


def test_encoder_output():
    from svgtoken.encoder.encode import body_of, salvage
    svg = make()[0]
    assert "".join(body_of(salvage(svg)).split()) == "".join(body_of(svg).split()) != ""
    last = svg[svg.rindex("<path"):svg.rindex("</g>")]
    loop = svg[: svg.rindex("</g>")] + last * 5 + '<path color="#12'
    assert body_of(loop) == "" and body_of(salvage(loop)).count("<path") == 4
    assert body_of("nothing") == ""


def test_encoder_schedule_is_independent_of_the_gpus():
    pytest.importorskip("safetensors")
    from svgtoken.encoder.train import schedule
    lengths = list(np.random.default_rng(0).integers(100, 900, 1000))
    one, total = schedule(lengths, 8, 1.5, 0, 1, 0, 1)
    two = [schedule(lengths, 8, 1.5, 0, 2, r, 1)[0] for r in (0, 1)]
    assert total == len(one) and [b for p in zip(*two) for b in p] == one[: 2 * len(two[0])]


def test_encoder_lora_roundtrip(tmp_path):
    from svgtoken.encoder import lora
    net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    x = torch.randn(3, 8)
    y = net(x)
    lora.inject(net, 2, 2, [r"^0$"])
    assert torch.equal(net(x), y)
    torch.nn.init.normal_(net[0].lora_B)
    lora.save(net, str(tmp_path / "l.safetensors"), dict(step=3))
    sd, meta = lora.read(str(tmp_path / "l.safetensors"))
    assert set(sd) == {"0.lora_A", "0.lora_B"} and (meta["rank"], meta["step"]) == (2, 3)


def test_scripts_name_known_options():
    from pathlib import Path
    root = ASSETS.parents[1]
    for sh, mod in (("train_decoder.sh", "decoder/train.py"), ("train_encoder.sh", "encoder/train.py")):
        text = re.sub(r"^#.*$", "", (root / "scripts" / sh).read_text(), flags=re.M).replace("--nproc_per_node", "")
        src = Path(ASSETS.parent / mod).read_text()
        for opt in set(re.findall(r"(?<!\w)--[a-z][a-z-]+", text)) - {"--master"}:
            assert f'"{opt}"' in src, (sh, opt)
