# Edgebind

Code artifact for **"Edgebind: Towards Edge-Compatible Audio-into-CLIP Alignment for
Text-Image-Audio Retrieval"** (CAISc 2026).

Edgebind aligns audio into the embedding space of a frozen CLIP model rather than
training a joint encoder from scratch. The text and image towers of OpenCLIP
ViT-B/32 (`hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K`) are loaded frozen and never
updated. Audio is encoded by an Audio Spectrogram Transformer
(`MIT/ast-finetuned-audioset-10-10-0.4593`) in which only the upper stack is
fine-tuned — encoder layers 9, 10 and 11 plus the final layernorm, with layers 0–8
frozen. The AST's first two output tokens (CLS and distillation) are averaged and fed
to a projection head — `Linear(768, 1024) → LayerNorm → ReLU → Dropout(0.3) →
Linear(1024, 512)` — whose output is L2-normalized into the shared 512-d CLIP space.
Training uses a symmetric InfoNCE objective (cross-entropy in both the audio→text and
text→audio directions over in-batch negatives, averaged) with a learnable temperature
initialized to `log(1/0.07)`, on the **development** split of Clotho v2.1.

This repository contains a single notebook, `edgebind.ipynb`. Everything described
below is drawn from that notebook; where the notebook is silent, this README says so
rather than guessing. See [Known gaps](#known-gaps) before relying on it — in
particular, **the notebook contains no retrieval evaluation code and no saved
outputs**, so the paper's reported metrics cannot currently be regenerated from it.

## Results

**Omitted.** Every cell in `edgebind.ipynb` was committed with its outputs stripped
(`"outputs": []`, `execution_count: null` throughout), and the notebook contains no
code that computes R@1/R@5/R@10, MedR, MeanR or mAP@10, no CLAP baseline, and no
frozen-AST ablation. Reproducing the paper's results table from this repository is not
possible as it stands. See [Known gaps](#known-gaps).

## Contents

`edgebind.ipynb` has six cells, in this order:

| # | Type | What it is |
|---|------|------------|
| 1 | code | `!pip install open_clip_torch transformers pandas torchaudio timm tqdm` |
| 2 | code | `!pip install torchcodec` |
| 3 | code | **Main Edgebind run.** Config, Clotho download, dataset, model, 20-epoch training, audio-embedding export, and a 5-prompt qualitative retrieval demo. |
| 4 | code | **Ablation: CLS-only pooling.** A full copy of cell 3 with `audio_features = last_hidden_state[:, 0]` in place of the CLS/distillation mean, writing to its own checkpoint and embedding filenames. |
| 5 | markdown | The text `CLS only` (it sits *after* the ablation cell it labels). |
| 6 | code | Interactive Colab demo: upload `.wav` and image files, index both, then text-search them from an `input()` loop. Requires `google.colab`. Its recorded execution status is `"aborted"`. |

Cells 3 and 4 define the same top-level names (`CONFIG`, `OpenCLIP_AST_Model`,
`train`, `save_audio_embeddings`, `predict_from_prompts`). Running cell 4 rebinds all
of them to the ablation — see [Reproducing](#reproducing).

## Setup

Reference environment, from the notebook's kernel and Colab metadata:

- **Python 3.12.12**
- Google Colab, `"accelerator": "GPU"`, `"gpuType": "T4"`

```bash
pip install -r requirements.txt
```

`requirements.txt` in this repository is generated from the notebook's two pip cells
and its imports. **The notebook pins no versions**, so neither does the requirements
file; the only constraint there (`torch>=2.4`) is inferred from the notebook's use of
the device-first `torch.amp.GradScaler("cuda", ...)` / `torch.amp.autocast("cuda", ...)`
signature, not stated in the notebook. `torch` is never installed by the notebook at
all — it uses whatever Colab preinstalls.

Two system packages are installed by the data-setup code via `apt-get`, and are
required for the download path to work as written:

```bash
apt-get install -y aria2 p7zip-full
```

The `apt-get` calls run with `check=False` inside a `try/except`, so on a machine
without `apt-get` they fail silently. Download then falls back to `curl`, but
extraction calls `7z` with `check=True` and will raise if p7zip is absent.

## Data

Clotho v2.1, Zenodo record [4783391](https://zenodo.org/records/4783391). The notebook
downloads it itself — `setup_clotho()` is called at the top of both `train()` and
`save_audio_embeddings()`, so no manual download is needed if the machine has network
access.

For a split `S`, it fetches two files from `https://zenodo.org/records/4783391/files`:
`clotho_captions_{S}.csv` and `clotho_audio_{S}.7z` (via `aria2c -x 16 -s 16 -k 1M`,
falling back to `curl -L`), then extracts the archive with `7z`. Extraction is skipped
if the target directory already holds 10 or more `.wav` files.

Expected layout, rooted at `CONFIG["data_root"] = "./Clotho_v2_1"`:

```
./Clotho_v2_1/
├── raw/
│   ├── clotho_captions_development.csv
│   └── clotho_audio_development.7z
└── audio/
    └── development/
        └── **/*.wav          # searched recursively; 7z may nest a folder
```

Audio files are located by a recursive glob and mapped **by basename**, so nesting
introduced by the archive does not matter. Caption rows whose `file_name` has no
matching `.wav` are dropped with a printed warning.

### Splits

`CONFIG["split"] = "development"`, and **both** `train()` and
`save_audio_embeddings()` are called with that value. The intended split assignment
(development = train, evaluation = primary metrics) is *not* what the notebook
implements: the embedding export and the retrieval demo both run over the training
split. A comment in cell 3 states that "validation/evaluation splits should be used by
the evaluation script, not training", but no evaluation script exists in this
repository. Changing `CONFIG["split"]` to `"evaluation"` before calling
`save_audio_embeddings()` would export embeddings over the evaluation split, but this
is an untested edit, not a code path the notebook exercises.

### Preprocessing

Each caption CSV has one row per audio file with five `caption_*` columns. Per item:

- downmix to mono, resample to 16 kHz;
- crop or zero-pad to `target_samples = 163840` (10.24 s at 16 kHz) — random crop when
  `is_training=True`, **centre** crop when `is_training=False`;
- `AutoProcessor` for `MIT/ast-finetuned-audioset-10-10-0.4593` produces the
  log-mel input;
- training only: SpecAugment, `FrequencyMasking(freq_mask_param=24)` and
  `TimeMasking(time_mask_param=40)`;
- caption selection: one of the five columns at random when training, always
  `caption_1` otherwise.

## Reproducing

### Configuration you must check first

All paths in `CONFIG` are relative (`./Clotho_v2_1`, and checkpoint/embedding files in
the working directory), so nothing needs rewriting for a local run. The values that do
require attention:

- **`WEIGHTS_FILE = "clotho_openclip_vitb32_optimized.pt"`** is hardcoded in cell 6 and
  is *not* read from `CONFIG`. If you download the released checkpoint (named
  `edgebind_v1.1`), rename it or edit this constant.
- **Cell 6 is Colab-only** (`from google.colab import files`, `files.upload()`) and
  ends in a blocking `input()` loop.
- `CONFIG["num_workers"] = 4`, `prefetch_factor=4`, `persistent_workers=True` — lower
  `num_workers` on a machine with few cores.
- `CONFIG["batch_size"] = 64` with `accum_steps = 1`, so the effective batch is **64**.
  The inline comment `# Effective Batch = 32 * 4 = 128` is stale and wrong.
- `CONFIG["target_length"] = 1024` is defined but never used anywhere.
- Both cell 3 and cell 4 end in `if __name__ == "__main__":`, which is always true in a
  notebook. **Executing either cell immediately starts a full 20-epoch training run.**
  To run only the export or the demo, comment out the `train()` call in that block.

### Order

1. **Cell 1**, then **cell 2** — install dependencies. Restart the runtime if your
   environment requires it after installing `torchcodec`.
2. **Cell 3** — the main run. Executing it performs, in sequence:
   1. `train()` — downloads and extracts Clotho v2.1 development, trains for
      `CONFIG["epochs"] = 20`, and on completion (only then; there is no per-epoch
      checkpointing) writes `clotho_openclip_vitb32_optimized.pt`.
   2. `save_audio_embeddings()` — rebuilds the model, loads that checkpoint, runs
      `forward_audio_only` over the same split with `is_training=False`, and writes
      `clotho_openclip_embeddings_optimized.pth`. That file is a dict with keys
      `"embeddings"` (an `[N, 512]` L2-normalized float tensor) and `"filenames"`
      (a list of `N` basenames, aligned by row).
   3. `predict_from_prompts([...])` — prints the top-3 filenames for five hardcoded
      prompts. This is a sanity check, not a metric.
3. **Cell 4** — the CLS-only ablation, same three stages, writing
   `clotho_openclip_vitb32_cls_only_ablation.pt` and
   `clotho_openclip_embeddings_cls_only_ablation.pth`.

   > Because cell 4 redefines `OpenCLIP_AST_Model`, `CONFIG` and the helper functions,
   > everything in the kernel after it refers to the ablation. To go back to the main
   > model, re-run cell 3 (or restart and run cell 3 alone).
4. **Cell 6** — optional Colab-only qualitative demo over your own audio and images.

There is no retrieval-evaluation stage to run: no cell computes recall, median rank,
mean rank or mAP.

### Optimization

- AdamW, `weight_decay=0.05`, in four parameter groups: AST layers 9–11 at `lr=5e-6`,
  AST final layernorm at `5e-6`, `audio_projection` at `2e-4`, `logit_scale` at `2e-4`.
- `CosineAnnealingLR`, `T_max = (batches_per_epoch // accum_steps) * epochs`,
  `eta_min=1e-6`, stepped once per optimizer step.
- CUDA mixed precision via `torch.amp.autocast("cuda")` and `torch.amp.GradScaler`,
  enabled only when `device == "cuda"`.
- `drop_last=True` on the training loader.

### Hardware and runtime

Notebook metadata records a **single NVIDIA T4** GPU. Cell 3's recorded execution
window spans **50 min 25 s** (`2026-05-07T18:24:49Z` → `19:15:14Z`) for the full 20
epochs plus embedding export; cell 4 spans the same duration. These come from cell
execution timestamps, not from a printed training log — the notebook has no saved
output.

## Checkpoint

Weights: **https://huggingface.co/harryfrz/edgebind**, file `edgebind_v1.1` (955 MB).

The notebook saves with `torch.save(model.state_dict(), ...)` — the **complete**
module state dict, not just the trained parameters. It therefore carries three key
prefixes: `ast.*` (the whole AST, including the frozen layers 0–8), `clip_model.*`
(the entire frozen OpenCLIP ViT-B/32 image *and* text towers), and
`audio_projection.*`, plus the scalar `logit_scale`. That is roughly 239 M parameters
in fp32, which matches the released file's 955 MB. It is loaded with a plain
`model.load_state_dict(torch.load(path, map_location=device))` — strict — so the class
must be reconstructed exactly, `clip_model` included, before loading. No optimizer
state, epoch counter, config or metrics are stored alongside the weights.

The notebook never references the Hugging Face repository, so nothing here confirms
that `edgebind_v1.1` is the same artifact as the `clotho_openclip_vitb32_optimized.pt`
the notebook writes; the file size is consistent with it, which is as far as this
repository lets you verify.

### Minimal load-and-embed

Assembled from cell 6's model definition plus cell 3's `is_training=False`
preprocessing. Note the divergence flagged under [Known gaps](#known-gaps): cell 6
head-crops long audio while cell 3's evaluation path centre-crops. The snippet below
uses the centre crop, matching the pipeline that produced the exported embeddings.

```python
import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from transformers import ASTModel, AutoProcessor
import open_clip

MODEL_NAME = "hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
WEIGHTS_FILE = "edgebind_v1.1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class OpenCLIP_AST_Model(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.ast = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
        self.clip_model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=None)
        self.audio_projection = nn.Sequential(
            nn.Linear(self.ast.config.hidden_size, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, embedding_dim),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward_audio(self, input_values):
        outputs = self.ast(input_values)
        feats = (outputs.last_hidden_state[:, 0] + outputs.last_hidden_state[:, 1]) / 2
        return self.audio_projection(feats)


model = OpenCLIP_AST_Model().to(DEVICE)
model.load_state_dict(torch.load(WEIGHTS_FILE, map_location=DEVICE))
model.eval()

ast_processor = AutoProcessor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
tokenizer = open_clip.get_tokenizer(MODEL_NAME)


def embed_audio(path):
    waveform, sr = torchaudio.load(path)
    waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform.squeeze(0)
    if sr != 16000:
        waveform = T.Resample(sr, 16000)(waveform)

    target = 163840  # 10.24 s at 16 kHz
    if waveform.shape[0] < target:
        waveform = torch.nn.functional.pad(waveform, (0, target - waveform.shape[0]))
    elif waveform.shape[0] > target:
        start = (waveform.shape[0] - target) // 2
        waveform = waveform[start:start + target]

    inputs = ast_processor(waveform, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        emb = model.forward_audio(inputs["input_values"].to(DEVICE))
    return emb / emb.norm(dim=-1, keepdim=True)


def embed_text(prompts):
    with torch.no_grad():
        emb = model.clip_model.encode_text(tokenizer(prompts).to(DEVICE))
    return emb / emb.norm(dim=-1, keepdim=True)


# Cosine similarity in the shared 512-d space:
# scores = embed_text(["waves hitting the shore"]) @ embed_audio("clip.wav").T
```

Images enter the same space via `model.clip_model.encode_image` after the OpenCLIP
preprocess transform, as in cell 6.

Note that `open_clip.create_model_and_transforms(MODEL_NAME, pretrained=None)` still
downloads pretrained weights, because the `hf-hub:` prefix resolves the checkpoint
from the Hub; `pretrained=None` only means no *additional* named tag is applied. Those
weights are then overwritten by the `clip_model.*` entries in the state dict.

## A note on naming

Some artifacts and in-code comments use the internal name **"Sage-Embed"** (for
example, `# Verified Sage-Embed v1.1 train/freeze configuration` in cells 3 and 4).
This refers to the same model as Edgebind. The released checkpoint's `v1.1` suffix
corresponds to that internal versioning.

## Scope

The notebook trains and runs inference under CUDA mixed precision on a T4. It does not
evaluate CPU inference, quantization, or on-device deployment, and contains no code for
any of them. The released checkpoint is an unquantized fp32 state dict.

## Citation

```bibtex
@inproceedings{edgebind2026,
  title     = {Edgebind: Towards Edge-Compatible Audio-into-CLIP Alignment for
               Text-Image-Audio Retrieval},
  author    = {Harikrishna C},
  booktitle = {CAISc},
  year      = {2026}
}
```

The repository records no author list, DOI, or page numbers; the author field above is
taken from the commit metadata and should be completed before use.

## License

CC BY 4.0, matching the OpenReview submission and the Hugging Face model repository.
No `LICENSE` file is currently present in this repository.

## Known gaps

Things a reader would need that the notebook does not provide:

1. **No results.** All cell outputs were stripped before commit. There are no training
   logs, no loss values, no timing printouts, and no metrics of any kind in the file.
2. **No retrieval evaluation code.** Nothing computes R@1/R@5/R@10, MedR, MeanR or
   mAP@10 in either direction. `predict_from_prompts()` prints top-3 filenames for
   five hardcoded prompts and nothing else. The paper's results table cannot be
   regenerated from this repository.
3. **No CLAP baseline.** The comparison model is not present in any form.
4. **The frozen-AST ablation is missing.** Only the CLS-only-pooling ablation
   (cell 4) is included.
5. **The evaluation split is never used.** Both training and embedding export run on
   `development`. Metrics computed from the exported embeddings would be
   train-on-train.
6. **No image-retrieval evaluation**, despite the paper's title. Images appear only in
   cell 6's interactive Colab demo, whose recorded execution status is `"aborted"`.
7. **No random seed.** Caption selection, crop offsets and SpecAugment masks are all
   unseeded across `random`, `numpy` and `torch`, so runs are not bit-reproducible.
8. **No dependency versions.** Neither pip cell pins anything, and `torch` is never
   installed at all. The constraints in `requirements.txt` are inferred from API
   usage, not declared by the notebook.
9. **No validation loop or early stopping.** The checkpoint written is whatever the
   model looks like after exactly 20 epochs; no intermediate checkpoints are kept and
   no model selection is performed.
10. **Preprocessing divergence between cells.** Cell 6 head-crops audio longer than
    10.24 s (`waveform[:target]`); cell 3's evaluation path centre-crops
    (`start = (curr_len - target) // 2`). The two produce different embeddings for
    long clips.
11. **Batch-level error handling is incomplete.** The training and export loops guard
    with `if batch["text"][0] == "error"`, which inspects only the first element of the
    batch. A file that fails to load at any other position is silently trained on as a
    zeros spectrogram paired with the literal caption `"error"`.
12. **MobileCLIP residue in cell 6.** The comments `# reparameterize_model not needed
    for ViT-B/32` and `# Encode using MobileCLIP Image Encoder` are leftovers; the cell
    uses OpenCLIP ViT-B/32 throughout. No MobileCLIP variant is included here.
13. **Checkpoint provenance is unverified.** The notebook writes
    `clotho_openclip_vitb32_optimized.pt` and never mentions the Hugging Face repo or
    the filename `edgebind_v1.1`.
14. **No `LICENSE` file**, and no `.gitignore` for the multi-hundred-MB artifacts the
    notebook writes into the working directory.
