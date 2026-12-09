# Fieldwise — Agricultural Vision

Next.js crop analysis website, FastAPI inference service, and a one-command EfficientNet-B3 training pipeline with unfamiliar-image rejection.

## Quick start

Use Python 3.11+ and Node.js 20+. On Windows, run the following from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements-model.txt
python -m backend.app.relevance
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8210
```

In a second terminal:

```powershell
cd frontend
copy .env.example .env.local
npm install
npm run dev
```

Open `http://127.0.0.1:3210`. The API runs at `http://127.0.0.1:8210` and OpenAPI docs at `/docs`. The default `INFERENCE_MODE=auto` loads a valid full export when one is installed; otherwise it uses clearly labeled mock inference. Set `INFERENCE_MODE=mock` to try all eight demo scenarios: healthy, diseased, unfamiliar crop, unfamiliar disease, non-agricultural, low confidence, invalid upload, and backend failure. In mock mode, images are validated, but scenario selection controls the result.

## Training on the laptop

Install a CUDA-enabled PyTorch and matching torchvision build using the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```powershell
python -m pip install -r backend/requirements-train.txt
python train.py --smoke-test
python train.py
```

`--smoke-test` runs one epoch on small subsets and writes only to `artifacts/smoke`. The full run writes to `artifacts/full`. Downloads and caches are under `data/`; no download or training occurs when starting the website/API. To continue an interrupted full run:

```powershell
python train.py --resume
```

Defaults are 224 × 224 RGB images, batch size 8, and up to 12 epochs (two classifier-head epochs, then backbone fine-tuning). CUDA mixed precision is used when available. On GPU out-of-memory, the script retries an epoch with smaller micro-batches and gradient accumulation. It checkpoints after every epoch, stops early after three unimproved validation macro F1 epochs, and logs to `artifacts/full/training.log`. The first epoch duration and estimated remaining training time are printed there. `--epochs` and `--batch-size` override defaults.

The script pins and records the revisions it downloads: `rohitashva/indian_crop_diseases`, `uoft-cs/cifar10`, `DigiGreen/Crop_Disease_Images`, and `pratikkayal/PlantDoc-Dataset`. It reads the primary ZIP's raw class folders, which include `Wheat_Healthy`, avoiding the published dataset viewer's broken label mapping. Before training it inventories labels and counts, filters unreadable and duplicate images, forms seeded known-class splits, and writes `preflight.json`. Classes without enough independent images for all splits are excluded. PlantDoc crop-condition pairs matching known classes are treated as external-known evaluation; disjoint unseen classes are reserved for agricultural OOD calibration and final OOD testing. Ambiguous names are reported and excluded. CIFAR-10 contributes 2,000 calibration and 1,000 distinct test images. Digital Green is used only for external evaluation on unambiguous single-diagnosis labels that match known classes.

The full export contains `model.pt`, `class_map.json`, `preprocess.json`, `ood_stats.npz`, `ood_calibration.json`, `evaluation.json`, and `source_manifest.json`. OOD fitting uses diagonal shared-covariance Mahalanobis distance on training features and energy from logits. The version 2 calibration uses median/IQR scaling and clips extreme scores before fitting a monotonic logistic combination on known/OOD validation data. It is thresholded for 95% known validation coverage. The final held-out tests report accuracy, macro F1, OOD AUROC, FPR95, confusion matrix, risk–coverage curve, and sample counts. FPR95 here is the fraction of OOD images accepted when 95% of known images are retained. Smoke-run metrics remain separate and are never served as real evaluation.

The API's `confidence` is the top softmax score; it is not a separately calibrated probability of correctness. The OOD threshold governs whether that score is shown at all.

The current PlantDoc class inventory provides unseen agricultural crops after conservative known-pair matching. It does not provide a separate measured test of new diseases on an otherwise known crop; the UI's unfamiliar-disease mock case is a demonstration, not evidence for that specific OOD subgroup.

## Measured run in this workspace

The completed 12-epoch full run produced `artifacts/full`. On 1,779 held-out primary images, accuracy was **95.67%** and macro F1 was **94.97%**. Across 1,988 held-out OOD images (988 PlantDoc and 1,000 CIFAR-10), AUROC was **0.9509** and FPR95 was **28.47%**. At the calibrated threshold, known-test coverage was **95.22%**, agricultural OOD rejection **50.51%**, and CIFAR-10 rejection **89.50%**. These are measured results in `evaluation.json`, not smoke-test numbers.

External known-class evaluation was weaker: **61/98 correct (62.24%)** on mapped PlantDoc images and **2/50 correct (4.00%)** on mapped Digital Green images. This is strong evidence of domain shift, especially for Indian field photography, and limits field readiness. The performance page shows these results. Do not treat the primary held-out accuracy as a guarantee for field photography; collect and label representative field images before relying on predictions. The model should be used for demonstration and further validation at this stage.

### Field rice investigation

Three user-supplied rice-blast photos were tested after the initial model repeatedly withheld them. One is a resized or cropped near-duplicate of an original Rice Blast training image; the other two were kept out of adaptation training. The original model ranked Blast first for two images and an unrelated crop condition first for the other, so relaxing the rejection threshold would produce a wrong accepted diagnosis.

The pinned [Paddy Doctor field dataset](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification) was downloaded and filtered for duplicates against every original split and the supplied photos. Two experimental exports were evaluated and **neither was installed as the live model**:

| Candidate | Field rice held-out accuracy | Unseen rice disease rejection | Supplied photos | Decision |
| --- | ---: | ---: | --- | --- |
| 24-class adaptation (`artifacts/field_candidate`) | 66.1% (772 images) | Not used as the live gate | 2 correct Blast, 1 wrong Corn Blight | Keep offline |
| Crop-confirmed rice specialist (`artifacts/rice_specialist`) | 80.9% (771 images) | 28.9% (471 images) | 3 correct Blast | Keep offline |

The rice specialist also rejected only 74.4% of 464 held-out examples from explicitly unsupported rice conditions. These are measured limitations, not demo figures. Its training includes five supported rice conditions, four additional classes used only to learn withholding, and a separate Downy Mildew class reserved unseen for final OOD testing. The three supplied photos are **qualitative checks**, not an accuracy estimate; the near-duplicate photo is not independent. Reproduce the experiments with `python field_adapt.py --epochs 3`, `python rice_specialist.py`, and `python rice_full.py --epochs 6`. The live API continues to use `artifacts/full` until a candidate improves both field recognition and unfamiliar-condition rejection on untouched data. Experimental exports carry a guard that prevents loading them as the general `/predict` service.

### Healthy paddy investigation (3 December 2026)

On 3 December the 23-class model lacked Rice Healthy. A negative number in the result card is the energy score used by the unfamiliar-image detector, not negative confidence. The submitted whole-plant paddy cutout was withheld by the live model. Its small, isolated whole-plant composition differs from the leaf close-ups used for training; it should not be presented as a validated diagnostic input.

The pinned, original-image [Bangladesh rice leaf dataset](https://huggingface.co/datasets/Project-AgML/rice_disease_classification_bangladesh) was added to a reproducible experimental adaptation (`python rice_plus.py --prepare-only`, then `python rice_plus.py --epochs 4`). Its revision, counts, duplicate quarantine, split manifest, and source mapping are recorded under `artifacts/rice_plus`. Healthy, Blast, and Tungro were added to known-class training; Leaf Scald and Insect were reserved for OOD calibration; Rice Stripes and Rice Leaffolder were untouched OOD test classes. The supplied photos were excluded from training. The candidate's 1,301-image known-class test measured **87.09% accuracy** and **88.02% macro F1**; field-rice accuracy was **84.44% on 771 Paddy Doctor images**, up from the prior rice specialist's 80.93% on that split. Across 298 held-out healthy rice images, 283 were classified Healthy (94.97% recall), with 15 classified as a disease. The supplied whole-plant cutout was still withheld. Crucially, only **0.85% of 470 separate unseen Bangladesh-condition images were rejected**. The candidate remains marked `experimental` and is **not served by the live API**, because it fails the required unfamiliar-disease behavior.

A separate [Rice Panicle Blast dataset](https://data.mendeley.com/datasets/86hc4xk5y3/1) was inspected for the whole-plant case. It contains 400 files in each of Healthy, Less Blast, and High Blast, but only 178 byte-unique images overall and 156 after near-duplicate filtering. Its images are isolated panicles rather than the supplied whole plant. It was not used for training or evaluation; a random file split would leak repeated images and overstate performance.

The [demo guide](demo_images/README.md) lists selected examples for the live service. The original benchmark covers leaf classification on the 23-class export.

### Installed Healthy Rice leaf classifier (4 December 2026)

The API now lists 24 crop conditions with the optional `artifacts/full/healthy_paddy.pt` installed. The new classifier uses a frozen EfficientNet-B3 rice feature extractor, a trained binary classification head and a distance check. It runs after the image relevance screen. Strong healthy evidence yields Rice � Healthy. Borderline healthy evidence can yield a withheld result. Other images continue through the general classifier. The general weights and original benchmark remain in `artifacts/full`.

Training used 11,003 leaf images, including 2,667 healthy rice examples. The added [LeafNet source](https://huggingface.co/datasets/LeafNet75/Rice-Disease-Classification-Dataset) contributed 1,219 healthy and 626 blast images after filtering. On 310 healthy Paddy Doctor and Bangladesh test leaves, the complete service returned 171 Healthy Rice results, 124 withheld results and 15 other labels. The Healthy Rice branch alone marked 12 of 3,877 negative test images as healthy before the relevance screen. These splits have been used in previous experiments. Whole-plant and grain-head photography was outside the healthy-leaf evaluation.

To reproduce using this workspace's original split manifests and rice feature extractor, install the training dependencies and run `python train_healthy_paddy.py`. Sources, splits, weights, training logs and measured results are in `artifacts/healthy_paddy`. Run `python train_healthy_paddy.py --verify-only` to repeat the service check. To install a verified branch, copy its `healthy_paddy.pt` into the matching base export and restart FastAPI. The service verifies the base weight hash before enabling the class.

## Serve the trained model

After a **full, calibrated** export has finished, install model dependencies and start the API. The default `auto` mode loads `artifacts/full`; an explicit `model` mode is also available:

```powershell
python -m pip install -r backend/requirements-model.txt
python -m backend.app.relevance
$env:INFERENCE_MODE="model"
$env:MODEL_DIR="artifacts/full"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8210
```

The model service loads the exported weights, class mapping, preprocessing, Mahalanobis statistics, and threshold. If any artifact is missing, comes from a smoke run, or uses an outdated OOD calibration, `/health` reports unavailable and `/predict` returns 503. The frontend then shows the measured `evaluation.json` through `/metrics`; otherwise it displays charts explicitly labeled as synthetic demonstration data. For a prepared live-model demonstration, see [`demo_images/README.md`](demo_images/README.md).

## API

`POST /predict` accepts multipart `image` (JPEG, PNG, or WebP, maximum 10 MB) and optional `mock_scenario` in mock mode. Success returns:

```json
{"accepted":true,"crop":"Wheat","condition":"Healthy","confidence":0.94,"energy_score":-8.4,"mahalanobis_distance":4.1,"rejection_reason":null,"inference_time_ms":1.2,"is_mock":true}
```

For rejected predictions, `crop`, `condition`, and `confidence` are null and `rejection_reason` explains why the prediction was withheld. Invalid files return 422; unavailable inference returns 503. Other endpoints: `GET /health`, `GET /classes`, `GET /history?status=accepted|rejected&limit=20&offset=0`, `GET /history/stats`, and `GET /metrics`. History is stored in SQLite (default `backend/data/history.sqlite3`) with metadata only; uploaded image bytes are discarded after the request. `DATABASE_PATH` and `FRONTEND_ORIGIN` can be set through environment variables.

## Checks

```powershell
python -m unittest discover -s backend/tests -v
cd frontend
npm run typecheck
npm run lint
npm run build
```

Training and evaluation results should be interpreted with the source counts and class mapping in the export. The tiny smoke run only proves that the pipeline executes; it is not an accuracy claim.

### Image relevance

The model service screens each photo locally with quantized CLIP before crop inference. Run `python -m backend.app.relevance` once to download the pinned weights. A clear non-crop subject returns `rejection_kind: "irrelevant"`. Ambiguous subjects and crops rejected by the disease classifier return `"withheld"`. Both omit crop, condition and confidence. Accepted results have a null rejection kind. The performance dashboard reports the crop classifier benchmark collected before this input screen.

### Rice grain heads

The live export includes a grain-head recognizer trained on frozen image embeddings. When a plant photo matches this view, the API returns `photo_subject: "grain_head"` with a withheld diagnosis. The interface explains that distinction and offers a leaf check. The existing performance dashboard describes the leaf classifier.

Run `python train_panicle.py` against the cached field, studio and leaf datasets to refit the recognizer and the experimental health classifier. Use `--exclude-photo PATH` to quarantine matching images. The run records its split manifest, fitted coefficients and validation/test counts under `artifacts/panicle`. The service uses the grain-head coefficients from `artifacts/full/panicle.json`.

The field test found grain heads in 32 of 33 labeled grain-head photos and routed 1 of 109 comparison leaf photos to the same result. The experimental health classifier called 5 of 20 diseased grain-head photos healthy. Health classification from grain heads is disabled. These results cover this small image collection. Training and evaluation use the Ahmed field-photo collection, Paddy Doctor, isolated rice panicles and primary crop leaves. [Ahmed et al.](https://doi.org/10.50908/grb.2.0_128) · [Isolated panicle dataset](https://data.mendeley.com/datasets/86hc4xk5y3/1)

### 24-condition refinement

With the local source datasets and the full model, healthy-rice and grain-head exports available, run `python improve_conditions.py` to fit the condition classifier. It uses the normalized features of both existing EfficientNet-B3 encoders. Validation selects the confidence required to revise an accepted label. Run `python improve_conditions.py --install` to install an approved artifact and its evaluation, then restart the project API on port 8210. The command checks the encoder fingerprints and class order before installation.

The paired test covers 1,701 labeled photos across all 24 conditions. Correct diagnoses increased from 1,210 to 1,285. Wrong diagnoses decreased from 149 to 74, and 342 submissions were withheld by each model. Correctness requires both crop and condition to match. The Performance page and `artifacts/domain_refinement/per_condition.csv` show the per-condition counts. Historical dataset splits have been used in earlier experiments. This comparison excluded images assigned conflicting roles across past models and screened held-out images for perceptual overlap, including mirrored copies. Source, farm and camera independence cannot be established for every photo.

The separate familiar-leaf recovery experiment (`evaluate_leaf_recovery.py`) and wheat experiment (`audit_wheat_source.py`, then `improve_wheat.py`) write candidate reports under `artifacts/domain_refinement`. Neither passed its release check. The wheat evaluation used the published BCDD partitions and excluded overlapping images. Keep `BCDD.zip` under `data/bcdd` to repeat it. Source revision and archive fingerprint are in `artifacts/domain_refinement/bcdd_source.json`. [BCDD dataset and attribution](https://huggingface.co/datasets/musfiqurtuhin/BCDD/tree/101305a41cf6a03d28a3c5bde0ecd6d919563ad0)
