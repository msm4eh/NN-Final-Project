# NN-Final-Project: Trash Classification

An image classifier that sorts photos of household waste into Copenhagen's waste sorting categories, using transfer learning on a pretrained CNN (PyTorch). We also look at what the model has learned with Grad-CAM heatmaps and embedding plots (PCA, t-SNE, UMAP).

**Problem:** waste put in the wrong bin can't be recycled. Given a photo of one item, the model picks one of Copenhagen's 7 bins. It is a fine-tuned ResNet-18 trained on cropped objects from TACO plus food-waste photos from TU Wien.

Access data here: 
- TACO: https://drive.google.com/file/d/1CTpIK4eI_UvPEsTt35dtYKXQNeJCk3TJ/view
- TU Wien: https://drive.google.com/file/d/1ar-aXw25KmKQ-Yg4XHSmgl-OZRepj49h/view?usp=sharing

## Setup

Requires **Python 3.11**.

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`pip install torch` installs the default build for your machine. To train on a GPU, follow the install command on pytorch.org for your CUDA version.

## Run the tests

```bash
pytest
```

## Data

Classes (7): madaffald, restaffald, papir, pap, plast, metal, glas. Defined in `configs/categories.yaml`, which also maps each source label to a class. 

Sources:
- TACO (https://github.com/pedropro/TACO): the Google Drive link above. Official annotations are used for training, validation and test. Unofficial annotations would be train-only, but they aren't in the download, so they aren't used (D-21).
- TU Wien (https://researchdata.tuwien.ac.at/records/27k90-dvw73) "Image Dataset of Domestic Organic Waste and Non-Organic Contaminants" (Wolling and Pal, CC BY 4.0, DOI 10.48436/27k90-dvw73) : food waste data

Known limitation: no hazardous-waste class (see [Known limitations](#known-limitations)).

### Download the data

`data/` is git-ignored, so images are never committed. Put the raw data in `data/raw/` (commands for Mac/Linux, run from the repo root):

1. **TACO** (about 2.7 GB): download `TACO.zip` from the link above, then
   ```bash
   mkdir -p data/raw/taco
   unzip -q -o ~/Downloads/TACO.zip -d data/raw/taco
   ```
2. **TU Wien** (about 5 GB zip, but we only use the 119 food-waste photos): download `tuwien.zip` from the link above, then extract only `images/organic/`:
   ```bash
   mkdir -p data/raw/tuwien_organic
   unzip -q -o ~/Downloads/tuwien.zip 'TUW_2024-SmartTrashCan_Organic_Waste_Dataset/images/organic/*' -d data/raw/tuwien_organic
   ```

Expected layout:
```
data/raw/
├── taco/TACO/data/
│   ├── annotations.json          # official TACO: 1,500 photos, 4,784 objects
│   └── batch_1/ … batch_15/
└── tuwien_organic/TUW_2024-SmartTrashCan_Organic_Waste_Dataset/images/organic/   # 119 .png
```

The TACO download contains no `annotations_unofficial.json`, so for now only official TACO is used.

### Prepare the train/val/test split

1. Crop each TACO object into its own image (script added in #23): `python scripts/make_crops.py` → `data/crops/crops.csv`
2. Split by photo (#8): `python scripts/prepare_data.py --seed 42` → `data/splits/{train,val,test}.csv`, plus a per-class count table

## Reproduce the results

Run from the repo root after preparing the split. Outputs go to `outputs/` (git-ignored).

```bash
python -m src.train --run-name final --seed 2                        # final model (backbone lr ÷ 10, D-24)
python -m src.evaluate --ckpt outputs/final/best.pt --split val      # metrics, predictions, confusion matrix
python scripts/run_gradcam.py --ckpt outputs/final/best.pt --output outputs/final/gradcam   # Grad-CAM heatmaps
python scripts/attention_in_box.py --ckpt outputs/final/best.pt      # how much attention falls on the object
python scripts/plot_embeddings.py --ckpt outputs/final/best.pt       # PCA, t-SNE, UMAP
python scripts/plot_embeddings.py --pretrained                       # ImageNet embeddings, needed by the next step
python scripts/analyse_embeddings.py --run final                     # embedding analysis
python scripts/make_figures.py --run final                           # copies the figures into figures/
```

The test split is used once, at the end: `python -m src.evaluate --ckpt outputs/final/best.pt --split test`.

**Mac:** if training crashes on the Apple GPU (mps), add `--device cpu` to `src.train`, and give the other scripts a CPU config:
`sed 's/^\(  device:\) auto/\1 cpu/' configs/default.yaml > outputs/cpu.yaml`, then pass `--config outputs/cpu.yaml`.

## Results

Learning-rate settings (#12), on val, mean ± std over seeds 1–3:

| Setting | Macro-F1 | Accuracy |
| --- | --- | --- |
| Frozen backbone | 0.529 ± 0.039 | 0.700 |
| Full fine-tune, same lr | 0.600 ± 0.033 | 0.713 |
| **Backbone lr ÷ 10 (chosen)** | **0.645 ± 0.030** | **0.748 ± 0.015** |

Final model (#12 setup, D-24: full fine-tune with backbone lr ÷ 10, seed 2, no imbalance handling, trained on CPU). For comparison, the #10 baseline (same lr everywhere, D-22) reached 0.704 val accuracy.

| Split | Accuracy | Macro-F1 | Accuracy on TACO | Accuracy on TU Wien |
| --- | --- | --- | --- | --- |
| Val | 0.762 | 0.678 | 0.754 | 1.000 |
| Test | 0.736 | 0.639 | 0.726 | 1.000 |

Key findings:
- Most mistakes are predicted as plast (the largest class), especially metal, restaffald and glas.
- On the #10 baseline, Grad-CAM attention mostly falls inside the object's box, not the background (#16).
- On the #10 baseline, our own kitchen photos of food were never predicted as madaffald (#16, see limitations).
- Imbalance handling (#13) raises papir recall from 0.14 to 0.49 but doesn't improve macro-F1, so the final model uses none.

### Figures

All figures and the commands that make them: [figures/](figures/README.md).

| Learning-rate settings (#12) | Confusion matrix (val) |
| --- | --- |
| ![](figures/lr_settings.png) | ![](figures/confusion_matrix_val.png) |

## Known limitations

- **No hazardous-waste class** (D-07): batteries, aerosols, paint and bulbs go to a wrong bin.
- **Madaffald scores are unreliable** (D-18): 119 of 127 madaffald images come from TU Wien, which the model scores 100% on, likely because of the shared bin background and near-duplicate photos rather than the food.
- **Class imbalance** (#13): small classes like papir and glas have low recall; weighted loss and oversampling didn't raise macro-F1 (D-27).
- **Only official TACO** (D-21): the unofficial annotations weren't available.

Every design choice and its reason is in [docs/decisions.md](docs/decisions.md).


## Project layout

See [AGENTS.md](AGENTS.md) for the folder layout and the rules for coding agents.

## Workflow

We follow the issue → PR → review workflow described in `# AI-Assisted Project Workflow.md`.
