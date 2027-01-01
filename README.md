<h1 align="center">SVG as Image Tokens: Unifying Visual Comprehension and Generation with Frozen Language Models</h1>

<p align="center">
Haoyu Zhao<sup>1</sup>, Xudong Wang<sup>2</sup>, Teresa Lyu<sup>2*</sup>, Ziyi Ye<sup>3*</sup>, Shuicheng Yan<sup>1</sup><br>
<sup>1</sup>National University of Singapore &nbsp; <sup>2</sup>Independent Researcher &nbsp; <sup>3</sup>Fudan University &nbsp; <sup>*</sup>Corresponding authors
</p>

<p align="center">
<a href="https://huggingface.co/gulucaptain/SVG-as-Token"><img alt="Weights" src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-SVG--as--Token-yellow"></a>
<a href="https://huggingface.co/datasets/gulucaptain/SVG-as-Token-Data"><img alt="Data" src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-SVG--as--Token--Data-yellow"></a>
<a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue"></a>
</p>

Image tokens need not be learned. **SVG-as-Token** writes an image as *semantic SVG*: one path per region, with its class name, mean colour and outline, in about 600 text tokens. A frozen language model reads this code to answer questions about an image and writes it to generate a new one. A flow matching decoder turns the code into a photo.

![Reconstruction, generation, understanding and self-correction with semantic SVG](assets/teaser.png)

## Method

```xml
<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="...">
<desc>A dog runs over the grass under a clear sky.</desc>
<g transform="..." ...><rect width="256" height="192" fill="#5b87a0"/>
<path color="#78aae6" data-sem="sky" d="M0 0l256 0 0 96 -256 0z"/>
<path color="#825028" data-sem="dog" d="M44 118l30-22 40 6 ..."/>
</g></svg>
```

![Overview of SVG-as-Token](assets/framework.png)

- **Semantic SVG.** A panoptic segmentation model turns a photo into paths. To meet the token budget, outlines are simplified first. Only if that is not enough are regions dropped, starting with the smallest.
- **Dual-conditioned decoder.** FLUX.2 [klein] 4B with LoRA. The rendered paths give the geometry, the class names and the description give the semantics.
- **Outline coarsening.** In training, outlines are randomly replaced by boxes, hulls and ellipses while the target stays the original photo, so the decoder also accepts the crude shapes that a language model writes.
- **Self-correction.** A generated image is turned back into semantic SVG, and the language model compares it with its plan and corrects it.

| Task | Module |
|---|---|
| Photo → SVG | `svgtoken.photo_to_draft` |
| SVG + question → answer | `svgtoken.answer` |
| Prompt → SVG | `svgtoken.text_to_draft` |
| SVG → photo | `svgtoken.decode` |
| Self-correction | `svgtoken.self_check` |
| Larger token budgets | `svgtoken.compose` |
| Photo → SVG without a segmenter (ablation) | `svgtoken.encoder.encode` |

The code calls a semantic SVG a *draft*.

## Results

| Task | SVG-as-Token | Reference |
|---|---|---|
| Reconstruction, COCO, PQ ↑ | **36.8** with 608 tokens | 36.4, full SVG trace with 9,068 tokens |
| CV-Bench 2D, Qwen3-8B without the image ↑ | **67.7%** | 50.4%, short caption; 57.2%, short caption with red box; 68.8%, detailed caption with red box |
| VQAv2, mean of six frozen models ↑ | **41%**, or **51%** with a one-sentence description | 31%, question only |
| GenEval, Qwen3-32B writing rectangles ↑ | **81.4%**, or **84.3%** after one round of self-correction | 82.2%, FLUX.2 [klein] |

Some CV-Bench questions refer to a red box. Its position is part of our input and of the two captions with red box, but not of the plain short caption. The 67.7% is without the description in the SVG (`--no-caption`); with it, the result is 67.1%.

The GenEval numbers are those of the released decoder. A second training seed reaches 78.1% without self-correction, and the mean of both is 79.8%.

## Installation

Python 3.12, Linux and an NVIDIA GPU. The parts need different versions of `transformers`, so they use separate environments. Run every command from the root of this repository.

```bash
git clone https://github.com/gulucaptain/SVG-as-Token.git && cd SVG-as-Token
python -m venv .venv      && .venv/bin/pip install -r requirements.txt            # segmenter, decoder, training
python -m venv .venv-vllm && .venv-vllm/bin/pip install -r requirements-vllm.txt  # language models
```

The decoder takes about 16 GB of GPU memory and Qwen3-32B in 8-bit precision about 47 GB. `--gpu-mem` sets the share of the GPU that vLLM may use (default 0.5); raise it on smaller cards, or pass a smaller model with `--model`.

### Weights

The code downloads what it needs from [`gulucaptain/SVG-as-Token`](https://huggingface.co/gulucaptain/SVG-as-Token) on first use.

| File | Used by |
|---|---|
| `decoder/final.safetensors` | `svgtoken.decode`, the decoder of the paper |
| `decoder/stage1.safetensors` | start of decoder training, stage 2 |
| `decoder/svg2real.safetensors` | start of decoder training, stage 1 |
| `encoder/merged/` | `svgtoken.encoder.encode`, full model |
| `encoder/lora_c2.safetensors`, `encoder/lora_c3.safetensors` | start of encoder training, stages c3 and c5 |

Every option that takes weights accepts a local file or a path in that repository. The language models, FLUX.2 [klein], Unlimited-SVG and the segmentation models come from their own repositories.

## Inference

### Understanding: photo → SVG → answer

```bash
.venv/bin/python -m svgtoken.photo_to_draft photos/*.jpg --out out/drafts      # --vocab ade for ADE20K classes
.venv-vllm/bin/python -m svgtoken.answer "How many dogs are there?" --svg out/drafts/park.svg
.venv-vllm/bin/python -m svgtoken.answer "Where is the dog relative to the bench?" --svg out/drafts/park.svg --choices left right
```

With `--choices` the model reasons before it answers, as on CV-Bench; without them it gives a word or a short phrase, as on VQAv2. `--questions file.jsonl` answers many questions at once; its format is in the header of [`answer.py`](svgtoken/answer.py). `photo_to_draft --no-caption` leaves out the description, and then no vision-language model is involved. Use it to match the CV-Bench result above.

### Generation: prompt → SVG → photo

```bash
.venv-vllm/bin/python -m svgtoken.text_to_draft "a red dog left of a bench" --out out/plans --samples 4
.venv/bin/python -m svgtoken.decode out/plans/*.svg --out out/images --sample-seeds
```

The model writes rectangles, which work best for new images; `--polygons` switches to outlines. `--prompts` takes a text file or GenEval's `.jsonl`. Files are named `<prompt>_<sample>`, and sample *n* is decoded with seed *n*.

One round of self-correction:

```bash
.venv/bin/python -m svgtoken.self_check readback out/images/*.png --out out/readback
.venv-vllm/bin/python -m svgtoken.self_check check --plans out/plans --readback out/readback --out out/checks
.venv/bin/python -m svgtoken.decode out/checks/retry/*.svg --out out/images_fixed --sample-seeds --seed-shift 100
```

`out/checks/retry` holds an SVG for each rejected image. Accepted images stay as they are.

### Reconstruction: photo → SVG → photo

```bash
.venv/bin/python -m svgtoken.photo_to_draft photos/*.jpg --out out/drafts
.venv/bin/python -m svgtoken.decode out/drafts/*.svg --out out/recon --seeds 0,1,2
```

If you have the full [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) trace of a photo, its elements can be added up to a token budget:

```bash
.venv/bin/python -m svgtoken.compose --drafts out/drafts --full full_svgs --out out/mixed --budget 0.35
.venv/bin/python -m svgtoken.decode out/mixed/*.svg --out out/mixed_images --level L0
```

<details>
<summary>Photo → SVG with a fine-tuned multimodal model instead of a segmenter</summary>

This is an ablation of the paper. Its regions are poorly localized, and the PQ of the decoded images stays below half of that with Mask2Former, so use the segmenter for anything else.

```bash
.venv-vllm/bin/python -m svgtoken.encoder.encode serve --port 10140        # keeps running
.venv-vllm/bin/python -m svgtoken.encoder.encode run photos/*.jpg --out out/drafts --port 10140
```
</details>

## Training

The language models are never trained. Only the decoder is, and the encoder of the ablation.

### Data

The training pairs are at [`gulucaptain/SVG-as-Token-Data`](https://huggingface.co/datasets/gulucaptain/SVG-as-Token-Data): 296,427 photos from Pexels, COCO train2017 and ADE20K with their semantic SVG and captions, download links for Pexels and COCO, and the full SVG traces of the Pexels photos. They are for non-commercial research only, and the photos keep the terms of their sources. The download is about 152 GB and takes at least as much space again once unpacked:

```bash
hf download gulucaptain/SVG-as-Token-Data --repo-type dataset --local-dir SVG-as-Token-Data
.venv/bin/python SVG-as-Token-Data/unpack.py --out data
```

This fills `DATA` (default `data/`) with everything that the decoder and encoder training below needs, where `<pp>` is the first two hex digits of `sha1(id)`:

```
index.parquet                        id, w, h, caption, split
photos/<pp>/<id>.jpg
svgs/<pp>/<id>.svg                   full Unlimited-SVG trace, cropped to the photo
svgs/<pp>/<id>.L1.svg ... .L3.svg    simplified versions of the trace
drafts/<pp>/<id>.svg                 semantic SVG of all photos
drafts_24k/<pp>/<id>.svg             semantic SVG of 24,000 photos (stage 1)
gt/                                  COCO and ADE20K with annotated regions
encoder_c2/, encoder_c3/             training pairs of the encoder
```

`encoder_c2/` and `encoder_c3/` are built by the encoder commands below.

<details>
<summary>Build the data from your own photos</summary>

You provide `index.parquet`, `photos/` and `svgs/`. The rest is built with:

```bash
P=".venv/bin/python -m svgtoken.prepare"; PHOTOS="--index data/index.parquet --photos data/photos"
$P label  $PHOTOS --out data/labels                                  # GPU; --rank / --world split the work
$P drafts $PHOTOS --svgs data/svgs --labels data/labels --out data/drafts
$P drafts $PHOTOS --svgs data/svgs --labels data/labels --out data/drafts_24k --n 24000

$P coco --images coco/train2017 --panoptic-json coco/annotations/panoptic_train2017.json \
        --panoptic-zip coco/annotations/panoptic_train2017.zip --gt data/gt
$P ade  --root ADEChallengeData2016 --instances annotations_instance --gt data/gt
$P caption   --gt data/gt                                            # GPU
$P gt-drafts --gt data/gt                                            # also writes data/gt/extra.parquet
```

`panoptic_train2017.zip` is inside COCO's `panoptic_annotations_trainval2017.zip`. `annotations_instance` is the ADE20K instance archive of the SceneParsing benchmark.
</details>

### Decoder

```bash
source .venv/bin/activate
scripts/train_decoder.sh 1                 # stage 1: 750 steps
scripts/train_decoder.sh 2 coarse 0        # stage 2: 1000 steps with outline coarsening, the decoder of the paper
scripts/train_decoder.sh 2 plain 0         # ablation: without coarsening
scripts/train_decoder.sh 2 blank 0         # ablation: without layout
```

Each stage starts from the released weights of the one before; `INIT=runs/decoder_stage1/ckpt_000750.pt` uses your own. The global batch is 80 images at 512 px, by default on 4 GPUs (`GPUS`, `BATCH`). `SPLIT=10` cuts each batch into ten parts and needs far less memory. Rerunning a command continues from `last.pt`.

`python -m svgtoken.decoder.checkpoint ckpt_001000.pt my_decoder.safetensors` strips a checkpoint to its weights, and `svgtoken.decode --ckpt` takes either file.

<details>
<summary>Encoder (ablation)</summary>

```bash
python -m venv .venv-encoder && .venv-encoder/bin/pip install -r requirements-encoder.txt
P=".venv/bin/python -m svgtoken.prepare encoder --photos data/photos --drafts data/drafts --extra-index data/gt/extra.parquet"
$P --out data/encoder_c2 --gt-repeat 2
$P --out data/encoder_c3

source .venv-encoder/bin/activate
scripts/train_encoder.sh c2 && scripts/train_encoder.sh c3 && scripts/train_encoder.sh c5
python -m svgtoken.encoder.merge runs/encoder_c5/lora_XXXXX.safetensors runs/encoder_merged
```

Stages c3 and c5 start from the released LoRA of the stage before; set `INIT` to chain your own runs. The released c2 used only 5,000 of the COCO images. Serve the result with `svgtoken.encoder.encode serve --model runs/encoder_merged`. If multi-GPU training hangs at start-up, try `NCCL_NVLS_ENABLE=0`.
</details>

## Limitations

- Semantic SVG can only name the classes of the segmentation model (133 for COCO, 150 for ADE20K). For other objects a caption is still more accurate.
- Flat outlines do not show contact, containment or depth.
- The decoder can merge or drop objects when a scene holds many of them.
- The appearance of the original photo is not kept: texture, light and material are invented by the decoder.

## Citation

```bibtex
@misc{zhao2026svgastoken,
  title  = {SVG as Image Tokens: Unifying Visual Comprehension and Generation with Frozen Language Models},
  author = {Zhao, Haoyu and Wang, Xudong and Lyu, Teresa and Ye, Ziyi and Yan, Shuicheng},
  year   = {2026},
  url    = {https://github.com/gulucaptain/SVG-as-Token}
}
```

## License

The code and the decoder weights are released under [Apache 2.0](LICENSE). The encoder is derived from [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) and keeps its MIT license. The decoder runs on [FLUX.2 [klein]](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (Apache 2.0). The segmentation and language models have their own licenses, and so do the photos of the training data.
