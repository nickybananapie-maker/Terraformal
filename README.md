# Terraformal

AI-powered architectural plan generation model. Takes house requirements as input and generates:
- Structured floor plan data (rooms, walls, doors, windows)
- GLTF 3D model (ready for rendering)
- Detailed cost estimate (materials + labour, 40+ countries)
- Build timeline breakdown

This repo is the **model only** — it exposes a REST API for integration into the main application.

---

## Architecture

```
Requirements (bedrooms, area, style, country)
        │
        ▼
 LayoutTransformer  ← trained on your PDF/CAD/3D blueprints
  (PyTorch, 512d)
        │
        ▼
  Floor Plan Dict   ──────────────────────────────┐
        │                                          │
        ▼                                          ▼
  Layout Builder                           Cost Estimator
  (room packing,                        (materials + labour,
   wall geometry)                        40+ regions, currency)
        │
        ▼
  GLTF 3D Builder
  (trimesh → .glb)
        │
        ▼
  REST API (FastAPI)
```

---

## Quick Start

```bash
cp .env.example .env          # fill in your settings
pip install -r requirements.txt

# Run API (no model checkpoint = /generate returns 503, all other endpoints work)
uvicorn api.main:app --reload

# Or with Docker
docker-compose up api
```

API docs available at `http://localhost:8000/docs`

---

## Training

### 1. Prepare your data
Place blueprint files (PDF, DXF, DWG, OBJ, GLB, FBX) into `data/raw/`

```bash
python scripts/prepare_data.py --input data/raw --output data/processed
```

Or upload via API:
```bash
curl -X POST http://localhost:8000/upload -F "file=@myplan.pdf"
```

### 2. Train

```bash
# Local (single GPU)
python scripts/train.py --config config/model_config.yaml --data data/processed

# Multi-GPU (cloud)
torchrun --nproc_per_node=4 scripts/train.py \
    --config config/model_config.yaml \
    --data data/processed \
    --devices 4 \
    --strategy ddp \
    --precision bf16-mixed

# Docker (GPU)
docker-compose run --rm trainer python scripts/train.py
```

Training tracks to WandB (set `WANDB_API_KEY` in `.env`) and saves checkpoints to `checkpoints/`.

### 3. Serve

```bash
MODEL_CHECKPOINT_PATH=checkpoints/last.ckpt uvicorn api.main:app
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/generate` | Generate a house plan from requirements |
| `POST` | `/estimate` | Cost estimate for an existing plan |
| `POST` | `/upload` | Upload blueprint for training data |
| `GET` | `/materials` | Browse material prices by region |
| `GET` | `/materials/regions` | List supported regions |
| `GET` | `/health` | Health check + model status |

### Example: Generate a plan

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "num_bedrooms": 4,
    "num_bathrooms": 2,
    "has_garage": true,
    "total_area_m2": 180,
    "style": "modern",
    "country": "AU",
    "include_cost_estimate": true
  }'
```

Response includes:
- `plan` — structured room/element data
- `cost_estimate` — full line-item breakdown in AUD
- `gltf_base64` — base64-encoded `.glb` 3D model

---

## Project Structure

```
terraformal/
├── api/                    REST API (FastAPI)
│   ├── routes/             generate, estimate, upload, materials
│   ├── schemas/            Pydantic request/response models
│   └── main.py             App factory + lifespan
├── model/
│   ├── architecture/       LayoutTransformer (decoder-only transformer)
│   ├── training/           Lightning training module
│   └── inference/          FloorPlanGenerator (checkpoint loading + generation)
├── data/
│   ├── parsers/            PDF, CAD (DXF/DWG), 3D model parsers
│   ├── preprocessing/      Tokenizer (floor plan ↔ token sequences)
│   └── datasets/           PyTorch Dataset
├── generation/
│   ├── floor_plan/         Layout builder (room packing + wall geometry)
│   └── gltf_export/        GLTF/GLB 3D model builder
├── cost_engine/
│   ├── materials/          Materials DB (60+ items, regional pricing)
│   ├── labor/              Labour DB (20 trades, regional rates)
│   └── pricing/            Full estimator (materials + labour + contingency)
├── config/
│   └── model_config.yaml   Model + training hyperparameters
├── scripts/
│   ├── train.py            Training entry point
│   └── prepare_data.py     Data preprocessing pipeline
├── tests/
├── Dockerfile
└── docker-compose.yml
```

---

## Adding Your Training Data

The more blueprints you provide, the better the model generates realistic layouts. Ideal training data:
- **Volume**: 500+ unique floor plans minimum; 5,000+ for good quality
- **Diversity**: Mix of house sizes, styles, countries
- **Format**: DXF is highest quality; PDF and 3D models also work
- **Labelling**: CAD files with named layers (WALLS, DOORS, etc.) produce the best results
