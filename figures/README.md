# Figures

Report figures for the final model (`outputs/final/best.pt`, val split). To remake them, run from the repo root (on a Mac add `--config outputs/cpu.yaml`, see the main README):

```bash
python -m src.evaluate --ckpt outputs/final/best.pt --split val
python scripts/run_gradcam.py --ckpt outputs/final/best.pt --output outputs/final/gradcam
python scripts/plot_embeddings.py --ckpt outputs/final/best.pt
python scripts/make_figures.py --run final
```

| File | What it shows | Made by |
| --- | --- | --- |
| `lr_settings.png` | Macro-F1 of the 3 learning-rate settings (#12), from `lr_settings.csv` | `make_figures.py` |
| `per_class_val.png` | Precision and recall per class | `make_figures.py` |
| `confusion_matrix_val.png` | Confusion matrix (share of each true class) | `src/evaluate.py` |
| `misclassified_val.png` | The 16 wrong predictions the model was most sure about | `src/evaluate.py` |
| `gradcam_glas_val.png`, `gradcam_metal_val.png` | Grad-CAM heatmaps for two weak classes | `run_gradcam.py` |
| `umap_class_val.png`, `tsne_class_val.png` | Val embeddings in 2D, coloured by class | `plot_embeddings.py` |

`lr_settings.csv` holds the #12 results (mean over seeds 1–3), because those runs are not in this repo.
