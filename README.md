# VerseProbe · Detecting edits to human writing

**AIGCTrustDetect at COLING 2027** · Task 1, Phase 2 · **infinity0823**  
[Technical report](technical_report.pdf) · [Official task](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules) · [CodaBench](https://www.codabench.org/competitions/18996/) · [Training protocol](plan.md)

VerseProbe classifies a single passage as human writing (0), model-generated writing (1), or a human draft refined by a model (2). The central question is how to recognize an edit when much of the original draft survives.

Two XLM-R Base classifiers first score all three classes. In a development comparison, 90 of their 114 errors involved human and refined texts. We therefore give those two classes a second look. A separate model reads three contiguous excerpts of the **same passage** after punctuation and spacing normalization. If the original decision is generated, that decision is final. Otherwise the model combines its new evidence with the original human-versus-refined margin.

```mermaid
flowchart LR
    A[One passage] --> B[288 and 384 token readers]
    B --> C{Highest class}
    C -->|Generated| D[Label 1]
    C -->|Human or refined| E[Compare margins]
    A --> F[Normalized 320 token reader]
    F --> E
    E -->|Positive| G[Refined · 2]
    E -->|Zero or negative| H[Human · 0]
```

The ordinary entry point is [specialist_predict.py](specialist_predict.py). Its prediction interface receives a string. The serializer handles record IDs and ordering separately. The earlier [two-reader release](https://github.com/plasticmemories-0823/verseprobe/tree/702441385c2c454a6079eec2dbba46813870a61f) remains available for the first upload. Its `run.py` and `reproduce.py predict-retrained` implement only the baseline.

| Goal | Route |
| --- | --- |
| Check the code with synthetic inputs | [Setup](#setup) |
| Rebuild all three classifiers from the official training file | [Train from source](#train-from-source) |
| Verify the exact parameter files after an authorized transfer | [Original checkpoint audit](#original-checkpoint-audit) |
| Inspect the evidence and limitations | [What changed](#what-changed) |

Code, manifests and aggregate diagnostics are public. The repository excludes raw data, neural parameters, token caches, passage-level scores and predictions.

## Setup

Run commands from the repository root in a fresh Python 3.12 environment. The reference run used Windows x86-64, Python 3.12.14 and PyTorch 2.8.0+cu128. CUDA inference and training use BF16 on GPU 0 and check its temperature through `nvidia-smi`. CPU runs use FP32.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `. .venv/bin/activate` in a POSIX shell. For the reference CUDA build, install the following wheel first.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU use, substitute `https://download.pytorch.org/whl/cpu` for the wheel index above. Then install the remaining pinned dependencies and verify the release.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py verify
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s . -p "test_specialist*.py" -v
mkdir private
```

The tests use generated inputs. They check label order, text-only scoring, window shapes, frozen layers, save/restore, calibration isolation, source and checkpoint metadata, and archive validation. They need neither a GPU nor competition data. Keep the original LF line endings, as the deployment checks file bytes.

### Obtain the public backbone

```sh
python -B reproduce.py fetch-base
```

This downloads only `config.json`, `tokenizer.json` and `model.safetensors` from the [pinned XLM-R Base revision](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) into `weights/base/`. [reader/windows.py](reader/windows.py) records all three expected SHA-256 values. With an existing snapshot, use `python -B reproduce.py fetch-base --from-dir private/base` to copy those files offline. Training and scoring use local files only.

### Obtain the official inputs

Use the unmodified UTF-8 files from the [organizers' downloads](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#downloads). The table gives the filenames used below and the SHA-256 values observed for this run. Rename the training file when saving it, or point `--source` to its original name.

| Official file | Local path | SHA-256 |
| --- | --- | --- |
| [train.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json) | `private/task1.json` | `621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b` |
| [testp2.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json) | `private/testp2.json` | `755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139` |

Use Phase 2 data only for evaluation. Training rejects any input other than the pinned training release. Neither test phase contributes to training, calibration, grouping, sampling or adaptation.

## Train from source

The whole procedure uses [the organizer's training release](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#downloads). Run these commands from the repository root after setup, with fresh output directories. To check only the partition and token cache first, add `--prepare-only` to the first command. Remove that flag and run the full sequence to train.

```sh
python -B reproduce.py train --source private/task1.json --device cuda
python -B specialist_data.py private/rebuild weights/base private/shift/data-dev
python -B specialist_train.py private/rebuild weights/base private/shift/data-dev private/shift/fit --device cuda --limit 76
python -B specialist_eval.py private/rebuild weights/base private/rebuild private/rebuild private/rebuild/dev-fusion/fusion.json private/shift --device cuda --limit 76
python -B audit_shift.py private/shift
```

The first command builds the two reference readers, their calibration, both sets of views and the pair's own historical diagnostics. The third reader sees only the human and refined members of the fitting triples. The audit measures development performance. Run the next two commands only if `private/shift/comparison-dev/audit.json` shows `admission_passed` as true.

```sh
python -B specialist_eval.py private/rebuild weights/base private/rebuild private/rebuild private/rebuild/dev-fusion/fusion.json private/shift --history --device cuda --limit 76
python -B audit_shift.py private/shift --history
```

These commands compare the locked extension on 2,806 historical triples. The [decision criteria](plan.md) were set before training the specialist. If both comparisons pass in the new run, score the official file with the new checkpoints. A failed comparison blocks this route. Retraining can change fitted coefficients, checkpoint bytes and labels.

```sh
python -B specialist_predict.py --base weights/base --dual private/rebuild --pair-fit private/rebuild/dev-fusion/fusion.json --pair-confirmation private/rebuild/blind-fusion/metrics.json --work private/shift --device cuda --limit 76 --source private/testp2.json --out private/retrained-output
```

The role of each file and the inference equations are in [the method notes](METHOD.md). The public reconstruction does not require the team's original parameter files.

## Original checkpoint audit

For a bitwise comparison, obtain the original trainable parameters through an authorized private channel. Keep the official data and all three parameter files out of version control. The exact outputs also depend on the numerical environment. Use the same Python, libraries, GPU precision and inference settings when comparing.

| Path under `private/authorized/` | SHA-256 |
| --- | --- |
| `reader288/reader.safetensors` | `13eabf5d6dd2d9959e1cd70acdcfe4cf93a5bd7214bac61c981ce225cb4d35ed` |
| `reader384/reader.safetensors` | `47d628c0babb65d7c2ea693fd232890a5b827df8114e5f8bf22bc59a832659bd` |
| `fit/reader.safetensors` | `e0984f49238030ae4b040d503a726b1ff06be407e3e20e9af9f09aaf00c46935` |

The first command stages the frozen pair. The second copies the public [specialist metadata](diagnostics/) into a new private directory alongside its original parameters. It leaves the public tree untouched.

```sh
python -B reproduce.py stage --weights private/authorized
python -B stage_specialist.py --weights private/authorized/fit/reader.safetensors --dest private/original-shift
python -B specialist_predict.py --base weights/base --dual weights --pair-fit weights/fusion.json --pair-confirmation weights/confirmation.json --work private/original-shift --check
python -B specialist_predict.py --base weights/base --dual weights --pair-fit weights/fusion.json --pair-confirmation weights/confirmation.json --work private/original-shift --device cuda --limit 76 --source private/testp2.json --out private/original-output
python -B package_shift.py --run private/original-output --out private/verseprobe-shift.zip
```

The check runs without evaluation data. Inference requires the unmodified Phase 2 input and an unused output path. The program verifies 1,000 IDs and the original order. The [packaging guard](package_shift.py) checks the three-reader identity against the published fit, coefficients and comparison records. It rejects a two-reader receipt. The archive contains only `prediction.json`, `technical_report.pdf` and the one-line `github_url.txt`. No command submits files to a service.

## What changed

All numbers below are three-class macro-F1 from labeled organizer training material. The middle-only condition keeps the middle 60% of each token sequence. In the normalized condition, typography is standardized for all three readers. Each interval is for the change from the reference pair to the complete classifier.

| Split | Input | Pair | Refit only | With specialist | Δ and 95% paired interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Original | 0.954038 | 0.955243 | **0.963311** | +0.009274 [+0.004027, +0.014935] |
| Development | Middle only | 0.936230 | 0.937021 | **0.939463** | +0.003233 [-0.001991, +0.008089] |
| Development | Normalized | 0.952835 | 0.954853 | **0.962511** | +0.009676 [+0.004436, +0.015362] |
| Historical | Original | 0.957071 | 0.957539 | **0.962911** | +0.005840 [+0.003213, +0.008576] |
| Historical | Middle only | 0.935291 | 0.935017 | **0.940439** | +0.005148 [+0.002275, +0.008097] |
| Historical | Normalized | 0.953746 | 0.953979 | **0.961959** | +0.008213 [+0.005344, +0.011168] |

The refit-only control adjusts the human/refined boundary with the two original readers. The development comparison uses five group-disjoint calibration folds and fixed neural parameters. The 830 development triples also select epochs, so the scores are exploratory. On the middle-only development comparison, the paired interval includes zero.

The fixed specialist corrected 96 mistakes and introduced 47 on 8,418 historical passages. These 2,806 triples did not train or calibrate the current model. Earlier experiments had used the partition. This is a retrospective check. Each interval resamples whole triples 2,048 times, with fits held fixed. It omits retraining variation and future domain shifts.

[Development evidence](diagnostics/comparison-dev/report.json) · [Historical evidence](diagnostics/comparison-blind/report.json) · [Verification](diagnostics/comparison-blind/audit.json) · [Exact coefficients](diagnostics/comparison-blind/lock.json)

The earlier pair received 0.8618 on the Phase 1 feedback set. That score belongs to the earlier pair alone. The final rank depends on the organizers’ Phase 2 evaluation.

## Attribution and limits

The encoder is [XLM-R Base](https://huggingface.co/FacebookAI/xlm-roberta-base) by Conneau et al. ([ACL 2020](https://aclanthology.org/2020.acl-main.747/)). The AIGCTrustDetect organizers supplied the task data and protocol. OpenAI Codex assisted with code, experiments, verification and drafting. All predictions use the local neural classifiers. Predictions can be wrong, particularly for edited texts. A label alone cannot establish misconduct.
