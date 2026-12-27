# DermAI

DermAI compares three local skin-image classifiers through a React/TypeScript frontend and a FastAPI inference backend. The backend loads exported model artifacts once at startup; it never runs the source notebooks in response to a web request.

The supplied notebooks are the model provenance:

- DINO V2: `C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv2_Skin_Disease_Classification.ipynb`
- DINO V3: `C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv3_ViT_S16_Skin_Disease_Classification.ipynb`
- SigLIP V2: `C:\Code1\SigLIP2_Skin_Disease_Classification.ipynb`

The inspected training data root is `C:\Code1\preprocessed data\preprocessed data\preprocessed_data`, with images under `processed_images`. DINO V2 uses duplicate-aware stratified group splitting (seed 42; 80/10/10 train/validation/test) and the notebook's 12-class feature cache. DINO V3 uses an outer 10-fold `StratifiedGroupKFold` (shuffle, seed 42) followed by a 9-fold inner split (shuffle, seed 43); its grouped train/validation/test manifests and cached CLS features are used by the exported feature head. SigLIP uses the corresponding outer 10-fold and inner 9-fold stratified group splits (seeds 42 and 43), preserving `family_id` and `feature_row`. The exact per-model mapping, data source, split details, dimensions, model head, and preprocessing are recorded in `backend/metadata/training_metadata.json` and exposed in Settings.

The mappings are loaded from the trained checkpoint (`class_names`/`classes`) or SigLIP's fitted `LabelEncoder`; startup cross-checks them against the inspected training metadata before marking a model online. DINO V2 uses ViT-S/14 frozen features and a trained 384-to-12 linear head. DINO V3 uses 384-dimensional CLS features, its notebook-fitted scaler, and the trained 384-to-128-to-12 MLP head. SigLIP uses the saved 768-dimensional image encoder, scaler, logistic-regression classifier, and label encoder. All inputs are RGB; DINO V2 uses the notebook's resize/crop/normalization, while DINO V3 and SigLIP use their saved Hugging Face image processors, which are checked against the notebook metadata.

## Export the trained artifacts

Create `backend/weights/` artifacts from the saved model outputs before starting the API:

1. **DINO V2** — the 12-class training cell writes `C:\Code1\preprocessed data\preprocessed data\preprocessed_data\fusion\models\dinov2_12class_linear_classifier.pth`. It includes `state_dict`, `input_dim`, `num_classes`, and `class_names`. The runtime pairs this linear head with the notebook's cached DINO V2 ViT-S/14 torch.hub backbone and 256-resize / 224-center-crop ImageNet normalization.
2. **DINO V3** — use `C:\Code1\preprocessed_data\dinov3_vits16_experiment\finetune_adamw\feature_head\best_feature_head.pt` from the notebook's `DINOv3FeatureHead` (feature-head v1) experiment and its matching fitted `StandardScaler` at `C:\Code1\preprocessed_data\dinov3_vits16_experiment\models\dinov3_feature_scaler.joblib`. The loader applies that scaler to the notebook's 384-dimensional CLS-token features before the head. Do not mix a scaler from a different feature extraction run.
3. **SigLIP V2** — run the notebook's classifier-training cell to create `siglip2_logistic_classifier.joblib`, `siglip2_feature_scaler.joblib`, and `siglip2_label_encoder.joblib` under `C:\Code1\preprocessed data\preprocessed data\preprocessed_data\siglip2_experiment\models`. These are the classifier and preprocessing objects used by that notebook; the server does not substitute a guessed PyTorch head. The image encoder and processor are read from `C:\Code1\models\siglip2` by default.

From a PowerShell prompt in `backend`, copy the notebook exports:

```powershell
python export_notebook_artifacts.py --skip-siglip
```

Use `--skip-siglip` while the SigLIP classifier exports are still pending. Once those files have been produced, run the command without that flag. The helper validates the complete requested set before copying and never loads serialized objects or executes notebooks.

Expected files:

```text
backend/weights/
  dinov2_best.pth
  dinov3_best.pt
  dinov3_feature_scaler.joblib
  siglip2_classifier.joblib
  siglip2_scaler.joblib
  siglip2_label_encoder.joblib
```

`joblib` files are Python pickle-based artifacts. Only use files produced by your own trusted training notebooks.

The notebook-produced checkpoints and classifier objects must preserve the class ordering used during training. DINO V2 and DINO V3 checkpoints must include their class-name arrays. DINO V3's `best_feature_head.pt` schema is `model_state_dict`, `classes`, `input_dim`, and `num_classes`.

At startup, the backend validates each checkpoint, classifier dimension, scaler, processor/backbone feature dimension, and original class mapping. The saved mappings contain 12 classes per model. DINO V2/V3 preserve `Benign Keratosis-like Lesions (BKL)` while SigLIP preserves its original `BKL` label. The shared identifier in `backend/metadata/class_identifier_aliases.json` is used only to compare cross-model agreement; individual model labels are never rewritten.

## Run the backend

Use Python 3.11 or newer. Install a PyTorch wheel appropriate for the machine's CPU/CUDA setup if the default package index does not match it.

```powershell
cd C:\Code1\app\app\app\backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The DINO V2 torch.hub source and pretrained checkpoint must be present in the local torch cache. DINO V3's `facebook/dinov3-vits16-pretrain-lvd1689m` Transformers files must be present in the Hugging Face cache, as in the notebook's local-only loading path. The SigLIP backbone path can be changed without copying its large weights:

```powershell
$env:SIGLIP_BACKBONE_PATH = "C:\Code1\models\siglip2"
uvicorn main:app --reload --port 8000
```

The API exposes `GET /api/health` and `POST /api/predict/{dinov2|dinov3|siglipv2}`. Each prediction accepts multipart form data with the file field named `image`. A successful classification returns:

```json
{
  "model": "DINO V2",
  "disease": "Nevus",
  "disease_id": "Nevus",
  "confidence": 96.4,
  "confidence_threshold": 66.5,
  "latency_ms": 182,
  "status": "complete",
  "predicted_class_index": 10,
  "top_predictions": [
    {"disease": "Nevus", "disease_id": "Nevus", "class_index": 10, "confidence": 96.4}
  ],
  "model_version": "illustrative",
  "class_mapping_verified": true,
  "class_mapping_id": "illustrative"
}
```

The response above is illustrative only. `confidence` is the model's probability-derived prediction confidence, not clinical accuracy. If the top confidence is below the model's validation-derived threshold, the API returns `status: "review_required"` and `disease: null`; the top candidates remain separately identified as candidates. The frontend labels the result for review and does not count it as a disease prediction for consensus.

The configured thresholds are in `backend/metadata/validation_calibration.json`. They were selected on the notebooks' saved validation features as the lowest maximum-probability threshold retaining at least 95% top-1 accuracy: DINO V2 66.53% (4,774/5,273 retained; 95.01% retained accuracy), DINO V3 88.60% (4,311/5,279; 95.01%), and SigLIP V2 64.90% (5,465/5,801; 95.00%). These are empirical validation-set reject thresholds only—not a clinical performance guarantee and not an out-of-distribution detector. An unfamiliar image may still receive a confident result; this limitation is surfaced in Settings and the medical disclaimer.

Consensus compares verified disease identifiers only when class mapping signatures match. It preserves each model's original displayed class label and reports average model confidence only across returned inferences.

Missing artifacts keep the API available in a degraded state; health reports each model's readiness and missing-artifact error, and that model's prediction route returns HTTP 503. Other loaded models remain usable. Uploads are limited to 15 MB and JPEG, PNG, or WebP.

## Model validation tests

From the project root, run:

```powershell
python -m unittest backend.tests.test_runtime_contract backend.tests.test_api -v
python -m unittest backend.tests.test_validation_parity -v
```

The validation-parity suite loads the actual checkpoints and compares backend inference on held-out images against the notebooks' cached validation features, checking predicted class index and confidence for all three models. It also verifies all 12-class mappings and their cross-model identifiers. These parity checks do not measure clinical suitability or detect out-of-distribution images.

## Run the frontend

```powershell
cd C:\Code1\app\app\app\frontend
Copy-Item .env.example .env
npm install
npm run dev
```

`VITE_API_BASE_URL` defaults to `http://localhost:8000`. The frontend checks backend and per-model status on load and every 15 seconds. It sends all three image requests concurrently with independent 30-second timeouts and handles each result separately.

Create and preview a production build:

```powershell
npm run build
npm run preview
```

DermAI provides AI-assisted image classification for research and educational purposes. Predictions are not a substitute for professional dermatological examination, diagnosis, or medical advice.
