# NN-Final-Project: Trash Classification

An image classifier that sorts photos of household waste into Copenhagen's waste sorting categories, using transfer learning on a pretrained CNN (PyTorch). We also look at what the model has learned with Grad-CAM heatmaps and embedding plots (PCA, t-SNE, UMAP).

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
- TACO (https://github.com/pedropro/TACO): the Google Drive link above. Official annotations are used for training, validation and test; unofficial annotations for training only.
- TU Wien (https://researchdata.tuwien.ac.at/records/27k90-dvw73) "Image Dataset of Domestic Organic Waste and Non-Organic Contaminants" (Wolling and Pal, CC BY 4.0, DOI 10.48436/27k90-dvw73) : food waste data

Known limitation: there is no hazardous-waste class. The model cannot recognize batteries, aerosols, paint or bulbs and will sort them into another bin.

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


## Project layout

See [AGENTS.md](AGENTS.md) for the folder layout and the rules for coding agents.

## Workflow

We follow the issue → PR → review workflow described in `# AI-Assisted Project Workflow.md`.
