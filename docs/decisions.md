# Decision log

Team decisions about the data, the classes and the tools, with the reason for each. Config files such as `configs/categories.yaml` only hold *what* the code uses; the *why* lives here.

**Adding a decision:** add a new entry at the end of its section with the next free number. Never delete an entry; if it changes, set the old one to `Superseded by D-xx` and add a new one. Change this file through a PR like any other change.

Statuses: **Accepted**, **Superseded**, **Open** (still to be decided).

---

## Data sources

### D-01: Use TACO as the main dataset
- **Status:** Accepted
- **Date / by:** 2026-11-17, team
- **Decision:** Use TACO (Trash Annotations in Context) as the only main dataset. TrashNet and the Kaggle 12-class garbage set are no longer used.
- **Why:** TACO photos show real litter in real scenes, which is closer to our goal than single objects on clean backgrounds.
- **Consequence:** TACO is an object-detection dataset (boxes around objects, several objects per photo), so we crop each object into its own image (see D-12).
- **Source:** #7 discussion, PR #21

### D-02: Add the TU Wien organic waste dataset for food waste
- **Status:** Accepted
- **Date / by:** 2026-11-22, team
- **Decision:** Add the TU Wien "Image Dataset of Domestic Organic Waste and Non-Organic Contaminants" (CC BY 4.0, DOI 10.48436/27k90-dvw73). Only the 119 pure organic photos are used, as madaffald.
- **Why:** TACO has only 8 food-waste objects, and food waste is a major category in real life.
- **Alternatives considered:** Dropping madaffald like farligt_affald (D-07). Rejected because food waste is too important to leave out.
- **Known risk:** All TU Wien photos come from one household's bin, while the other classes come from TACO, so the model may learn the background instead of the food. To be checked in experiment #16. The 324 contaminated photos also contain food waste and could be cropped later using their masks.
- **Source:** PR #22

### D-03: Use both TACO annotation files, but validate and test on official data only
- **Status:** Accepted
- **Date / by:** 2026-11-22, team
- **Decision:** Use both `annotations.json` (official) and `annotations_unofficial.json`. Unofficial TACO goes into the training set only. Validation and test use official TACO plus the team-verified TU Wien photos.
- **Why:** More training data helps, but the unofficial labels are less checked, so keeping them out of val/test keeps our reported accuracy trustworthy.
- **Source:** PR #22

### D-19: Unofficial TACO is optional in code
- **Status:** Accepted
- **Date / by:** 2026-12-01, team
- **Decision:** `scripts/make_crops.py` uses `annotations_unofficial.json` if it exists and otherwise prints a warning and continues with official TACO only. We plan to download the unofficial annotations before #10.
- **Why:** The file is not in our Drive download, and the crops are needed now for #8 and #9.
- **Consequence:** D-03 still applies: once added, unofficial TACO goes into training only.
- **Source:** #23
- **Partly superseded by D-21:** the plan to download unofficial TACO before #10.

### D-21: Train the #10 baseline on official TACO only; compare unofficial TACO later
- **Status:** Accepted
- **Date / by:** 2026-12-02, team (proposed by msm4eh in PR #35)
- **Decision:** The #10 baseline uses official TACO plus TU Wien only, so #10 does not block #11, #14 and #15. One person downloads unofficial TACO with TACO's `download.py`, records how many of the 3,831 photos arrive and adds the steps to the README. A new experiment issue then compares the same model with and without unofficial data.
- **Why:** Unofficial labels are less checked, so we measure whether it helps instead of assuming it does. Val and test are the same either way, because train-only rows are set aside before the split (D-03).
- **Supersedes:** the "download before #10" part of D-19.
- **Source:** PR #35

---

## Classes

### D-04: Food and drink cartons go into plast
- **Status:** Accepted
- **Date / by:** 2026-11-10, team (checked on affald.kk.dk)
- **Decision:** No separate carton class; cartons are mapped to plast.
- **Why:** Copenhagen collects cartons in the same bin as plastic, so a bin-level classifier does not need to tell them apart. The first AI-drafted class list had cartons as a separate class; checking kk.dk corrected this.
- **Source:** PR #19

### D-05: Predict bins, not litter types
- **Status:** Accepted
- **Date / by:** 2026-11-17, team
- **Decision:** TACO's 60 fine-grained labels (e.g. Clear plastic bottle, Plastic film, Crisp packet) are mapped to the Copenhagen bin they belong in. The mapping is `datasets.taco.map` in `configs/categories.yaml`.
- **Why:** The goal is to tell people which bin to use, not to name the exact item.
- **Source:** PR #21

### D-06: Keep restaffald as a real class
- **Status:** Accepted
- **Date / by:** 2026-11-22, team
- **Decision:** Keep residual waste as a class, even though it is a catch-all.
- **Why:** Without it, the model would have to put items like cigarette butts into a recycling bin, which is wrong and harmful.
- **Source:** PR #22

### D-07: Drop the farligt_affald (hazardous waste) class
- **Status:** Accepted
- **Date / by:** 2026-11-22, team
- **Decision:** No hazardous-waste class. TACO's Battery and Aerosol labels are dropped.
- **Why:** TACO has too few hazardous objects to split into train/val/test. The web-scraped datasets we found were unlicensed, full of duplicates and off-domain.
- **Known limitation:** The model cannot recognise batteries, aerosols, paint or bulbs and will sort them into another bin, which is wrong in Copenhagen. This must be reported in the evaluation (#11).
- **Supersedes:** the earlier plan to map Battery and Aerosol to farligt_affald.
- **Source:** PR #22

### D-08: Drop tekstilaffald (textiles)
- **Status:** Accepted
- **Date / by:** 2026-11-17, team
- **Decision:** No textile class. TACO's 7 Shoe objects are dropped.
- **Why:** TACO has no clothes or textiles, and a class with no images cannot be trained. Re-add if another dataset provides textile images.
- **Source:** PR #21

### D-09: Other Copenhagen schemes left out
- **Status:** Accepted
- **Date / by:** 2026-11-10, team
- **Decision:** Bleaffald (nappies), Elektronik, Stort indbo, Haveaffald and Træ are not modelled.
- **Why:** No image data, and most are outside the scope of photos of household items.
- **Source:** PR #19

### D-10: Reroute four previously dropped TACO labels
- **Status:** Accepted
- **Date / by:** 2026-11-22, team (verified on kk.dk by Mackey and Penelope)
- **Decision:** Paper cup, Pizza box and Wrapping paper → restaffald; Broken glass → glas.
- **Why:** These match the kk.dk sorting guidance and add useful data. The other dropped labels (e.g. Other carton, Meal carton, Rope & strings) stay dropped because they are ambiguous and have too few objects to be worth the debate.
- **Source:** PR #22

### D-11: Deposit (pant) bottles go to their material's bin
- **Status:** Accepted
- **Date / by:** 2026-11-22, team
- **Decision:** Bottles are mapped by material (plast, glas, metal), whether or not they carry a deposit.
- **Why:** A photo cannot show whether an item has a deposit, and the model only predicts waste categories.
- **Source:** PR #22

---

## Data preparation

### D-12: Crop each object and split by photo
- **Status:** Accepted
- **Date / by:** 2026-11-17, team
- **Decision:** Crop every annotated TACO object into its own image with one label. All crops from the same photo must go into the same train/val/test split.
- **Why:** Our model is a classifier (one image in, one class out). Crops from one photo share background and lighting, so splitting them across train and test would make test accuracy look better than it really is.
- **Alternatives considered:** Multi-label classification of whole photos. Rejected because it would mean rewriting #10, #11, #15 and #17.
- **Source:** #7 discussion, #8, #23

### D-13: Accept the class imbalance for now
- **Status:** Accepted
- **Date / by:** 2026-11-22, team
- **Decision:** Keep the data as it is (plast has about 2,000 objects; pap about 80) and deal with imbalance later.
- **Why:** Handling it is the subject of experiment #13.
- **Source:** PR #22

### D-14: Minimum crop size and padding
- **Status:** Accepted
- **Date / by:** 2026-12-01, team
- **Decision:** Skip boxes whose width or height is below 32 px (checked before padding). Pad each kept box by 10% of its width and height on each side, then clip it to the upright photo.
- **Why:** Tiny crops, mostly cigarette butts, are too blurry once enlarged to 224×224 to learn from. At 32 px, restaffald in official TACO drops from about 970 to about 626 objects, which we accept. Padding keeps object edges from being cut off and gives the model some context.
- **Source:** #23

### D-15: Make crops square by padding, or stretch them?
- **Status:** Accepted
- **Date / by:** 2026-12-01, team
- **Question:** Pad each crop to a square before resizing to 224×224, or resize directly (which distorts long objects like straws and bottles)? Add vertical flip or rotation to training augmentation?
- **Decision:** Pad each image to a square, then resize to 224×224 and normalise with ImageNet mean/std. Padding and rotation corners use the ImageNet mean colour (set before colour jitter, which shifts it slightly in training). Training only: `RandomResizedCrop` with `scale=(0.7, 1.0)` and `ratio=(1.0, 1.0)`, horizontal flip, rotation of up to about 15° and small colour jitter. No vertical flip. Val/test have no randomness.
- **Why:** Padding keeps the real shape of long objects. `ratio=(1.0, 1.0)` is needed because the default random crop stretches images and would undo the padding. The gentle crop scale avoids cutting small objects away. The mean colour becomes about 0 after normalisation (before colour jitter), so it adds no strong black bars.
- **Alternatives considered:** Resizing directly to 224×224. Rejected because it distorts long objects.
- **Source:** #9

### D-18: Near-duplicate TU Wien photos across splits
- **Status:** Accepted as a known limitation
- **Date / by:** 2026-12-06, Cosette (#16)
- **Question:** The split (#8) only removes byte-identical files. All 119 TU Wien photos come from one bin over six months, so near-identical photos can land in both train and test and make madaffald look better than it is. Do we need a near-duplicate check?
- **Evidence:** madaffald looks far easier than it is. Val accuracy is 1.000 on TU Wien vs 0.694 on TACO (#11). The TU Wien photos form their own island in the embeddings, already before fine-tuning (#15, D-23). The only TACO food image in val is misclassified, and none of 8 own kitchen photos, including unpackaged food, was called madaffald (#16).
- **Decision:** No near-duplicate grouping is added. Near-duplicates and the shared bin background (D-02) both inflate madaffald, and we can't tell them apart with this data. madaffald scores on our val and test sets are reported as unreliable.
- **Follow-up:** More varied food-waste photos would be needed to fix it.
- **Source:** review of PR #28, #11, #15, #16

### D-20: Flag boxes that fall mostly outside the upright photo
- **Status:** Accepted
- **Date / by:** 2026-12-01, team
- **Decision:** After turning a photo upright, a box with less than 50% of its area inside the photo is counted as "outside" (`min_box_inside: 0.5` in `configs/default.yaml`). It is still cropped if any part is inside; the count is a warning flag, not a separate outcome.
- **Why:** A large "outside" count would mean the EXIF rotation and the TACO boxes don't line up, so the crops would show the wrong thing. On official TACO it is 0.
- **Source:** #23, review of the PR

---

## Training

### D-22: Baseline training settings
- **Status:** Accepted
- **Date / by:** 2026-12-03, Penelope (review of PR #35)
- **Decision:** Fine-tune all layers of an ImageNet-pretrained ResNet-18 with AdamW (lr 3e-4, weight decay 0.01), cross-entropy without class weights, a cosine learning-rate schedule over at most 30 epochs, and early stopping on val loss with patience 5. `best.pt` is the epoch with the lowest val loss.
- **Why:** These are common fine-tuning defaults, not tuned values; hyperparameter search is out of scope for #10. Class weights are left out because imbalance is the subject of #13.
- **Result:** Best val accuracy 0.7044 (epoch 2) against a majority baseline of 0.5509; early stop after epoch 7.
- **Source:** #10, PR #35
- **Partly superseded by D-24:** the single learning rate for all layers.

### D-24: Use a lower learning rate for the backbone
- **Status:** Accepted
- **Date / by:** 2026-12-06, Penelope (experiment #12)
- **Decision:** Fine-tune all layers, with the backbone at one tenth of the final layer's learning rate (`train.backbone_lr_factor: 0.1`; final layer `lr` 3e-4).
- **Why:** Over 3 seeds, val macro-F1 was 0.645 ± 0.030 with this setting, against 0.600 ± 0.033 with the same learning rate everywhere and 0.529 ± 0.039 with a frozen backbone. The lower backbone rate beat the same-rate setting in every seed (by 0.034 to 0.054), though with 3 seeds and a small val set the difference is modest.
- **Alternatives considered:** Frozen backbone (underfits, gap 0.05); same learning rate for all layers (the #10 baseline, D-22).
- **Supersedes:** the single learning rate in D-22.
- **Source:** #12

### D-27: How class imbalance options and macro-F1 without madaffald are computed
- **Status:** Accepted
- **Date / by:** 2026-12-06, Cosette (#13)
- **Decision:** `train.imbalance` (default `none`, override `--imbalance`) chooses one of three options. `weighted_loss` uses cross-entropy with class weights `n_total / (n_classes × n_class)`, counted on the train split. `oversample` replaces shuffling of the train loader with a `WeightedRandomSampler`: each image gets weight `1 / n_class`, draws are with replacement, one epoch is as many draws as the train split has images, and the sampler is seeded with `data.seed`. Val loss, and so early stopping and the choice of `best.pt`, is always unweighted. `metrics.json` also gets `val_macro_f1_without_madaffald`: the mean F1 of the other 6 classes, with madaffald images kept in val, so mistakes into or out of madaffald still count against the other classes.
- **Why:** The train split is dominated by plast (D-13) and the baseline favours it (#16). An unweighted val loss makes all options pick their epoch the same way, so differences come from training only. madaffald scores are unreliable (D-18), so a macro-F1 without them shows whether the rare TACO classes actually improve. Keeping madaffald images (instead of dropping them first) matches `f1_score(..., labels=<6 classes>, average="macro")` and does not hide confusions with madaffald.
- **Alternatives considered:** Dropping madaffald images before computing macro-F1 (rejected: hides confusions with madaffald); weighting the val loss too (rejected: options would pick epochs by different criteria).
- **Result:** Over seeds 1 to 3, val macro-F1 was 0.643 ± 0.020 (none), 0.631 ± 0.012 (weighted_loss) and 0.643 ± 0.021 (oversample), and val accuracy 0.747, 0.718 and 0.699. Both options raise papir recall (0.14 to 0.31 and 0.49) but lower plast recall (0.88 to about 0.80), so macro-F1 does not improve. The default stays `none`. `oversample` is the better choice if catching papir matters more than plast accuracy.
- **Source:** #13

---

## Explainability

### D-25: How "attention in box" is measured
- **Status:** Accepted
- **Date / by:** 2026-12-05, Cosette
- **Decision:** For each TACO crop in val, the share is the Grad-CAM mass on pixels whose centre lies inside the object's box, divided by the total mass, at the 224×224 network input. Grad-CAM targets the predicted class. The box is the raw annotation box (not the padded crop window), recomputed from the annotation JSON with `pad_and_clip_box`, clipped to the crop window (boxes can extend past the photo edge, D-20), then mapped through pad-to-square and resize. The box's share of the input area is reported next to it as the value a uniform heatmap would give. An all-zero heatmap gives no value (NaN).
- **Why:** The predicted class is the one whose evidence we want to locate, also for wrong predictions. Without the uniform baseline a share cannot be read: 0.7 is strong for a box covering 30% of the input and meaningless for one covering 80%.
- **Source:** #16 (step 1)

---

## Tools

### D-16: PyTorch and Python 3.11
- **Status:** Accepted
- **Date / by:** 2026-11-10, team
- **Decision:** Use PyTorch with torchvision on Python 3.11.
- **Why:** Grad-CAM and embedding extraction need access to internal layers, which PyTorch hooks support directly, and torchvision provides the pretrained ResNet-18.
- **Alternatives considered:** Keras.
- **Source:** PR #18

### D-17: Choice of Grad-CAM implementation
- **Status:** Accepted
- **Date / by:** 2026-12-02, team
- **Question:** Write Grad-CAM by hand with PyTorch hooks, or use the `pytorch-grad-cam` library?
- **Decision:** Write it by hand in `src/explain/gradcam.py`. A forward hook on `layer4` saves the activations and `torch.autograd.grad` gives their gradients.
- **Why:** About 50 lines, no new dependency, and D-16 chose PyTorch for hook access. `autograd.grad` leaves the parameters' `.grad` untouched and leaves no tensor hook behind.
- **Alternatives considered:** `pytorch-grad-cam`. Rejected because it adds a dependency for little code.
- **Source:** #14

### D-23: Embedding plots: standardise features, fixed t-SNE and UMAP settings
- **Status:** Accepted
- **Date / by:** 2026-12-05, team (#15 planning)
- **Decision:** Plot the 512 pooled ResNet-18 features of the val images only. Standardise the features with `StandardScaler` (zero mean, unit variance per feature) before PCA, t-SNE and UMAP. t-SNE uses perplexity 30; UMAP keeps its defaults (`n_neighbors` 15, `min_dist` 0.1). All three use seed 42 (`embeddings:` in `configs/default.yaml`). The misclassified-points plot is made for the trained model only.
- **Why:** Without scaling, a few features with large values would dominate the distances, so PCA would mostly show those features. Perplexity 30 and the UMAP defaults are common starting points, not tuned values. The ImageNet model's final layer is random, so its errors carry no meaning.
- **Caveat for the report:** In t-SNE and UMAP, the distances between clusters and the cluster sizes do not mean much; only which points are neighbours does. PCA is the more faithful view, though it separates the classes less.
- **Alternatives considered:** Projecting the raw features. Rejected for the reason above.
- **Source:** #15

### D-26: Embedding analysis: how the numbers are measured
- **Status:** Accepted
- **Date / by:** 2026-12-06, team (#17 planning and review)
- **Decision:** `scripts/analyse_embeddings.py` measures the saved val embeddings of #15 only. Settings are in `embedding_analysis:` in `configs/default.yaml` (5 folds, 3 pairs, probe `max_iter` 1000, `class_weight` balanced); the seed is `embeddings.seed`.
  - **Silhouette:** Euclidean, in all 512 standardised dimensions. A class with one row gets `nan` per class (scikit-learn scores it 0 in the overall mean).
  - **Without TU Wien:** drop the `tuwien` rows first, then fit `StandardScaler` again on what is left. For the probe, also drop madaffald, because only one TACO madaffald crop remains in val. The silhouette keeps that crop (per-class `nan`, overall effect at most 1/504).
  - **Closest pairs:** Euclidean distance between class means in the standardised space.
  - **Top confusions:** share of true *a* predicted as *b* plus share of true *b* predicted as *a*, from the trained model's saved predictions; the raw counts are saved too.
  - **Match:** the number of the 3 closest centroid pairs that are also among the 3 top confusions.
  - **Probe:** `StandardScaler` + `LogisticRegression` refitted in each fold of `StratifiedGroupKFold` (grouped by `image_id`, D-12; shuffled with the seed). Macro-F1 averages over every class in the probe's input in every fold, with `zero_division=0`: all 7 classes on all rows, the 6 remaining classes without TU Wien.
- **Why:** Only val embeddings exist (#15), so the probe uses grouped cross-validation on val instead of train/val; grouping by photo keeps crops of the same photo out of both sides, as in D-12. Macro-F1 because plast is 55% of val. A fixed class list keeps folds comparable when a fold misses a small class; madaffald is left out of that list in the no-TU-Wien probe, because a class with no rows would always score 0 and cap the macro-F1 at 6/7. Scaling inside each fold keeps held-out statistics out of the probe. Refitting the scaler without TU Wien keeps the island's spread from shaping the scale. Shares instead of counts in the confusions, so plast's size does not decide the ranking.
- **Alternatives considered:** Extracting train embeddings for a train/val probe (more code and a new extraction; out of scope for #17). Scaling once on all rows before the folds (leaks held-out statistics). `labels=range(7)` in the no-TU-Wien probe (adds a class that is always 0).
- **Caveat for the report:** In 512 dimensions, silhouette scores close to 0 are common even when a linear probe separates the classes reasonably, because distances concentrate. Read them as a comparison between the two models, not as an absolute measure.
- **Source:** #17
