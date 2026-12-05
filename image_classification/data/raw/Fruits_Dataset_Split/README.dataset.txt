Fruits Dataset -- Classification Train/Valid/Test Split
=========================================================

Generated: 2026-09-21T19:23:28.591317Z
Source dataset: shamimhasan8/fruits-dataset (Kaggle)
Discovered class-folder root at build time: /kaggle/input/datasets/shamimhasan8/fruits-dataset/Fruits Dataset
Structural reference dataset: BengalDeltaFish (Mendeley, DOI 10.17632/ywfx54ktvn.3)

WHAT THIS IS
------------
This package mirrors the FOLDER STRUCTURE of the reference dataset:
  <split>/images/   <split>/labels/   data.yaml   README files
with a stratified 70% / 20% / 10% train/valid/test split, same as the reference.

CURATED SUBSET, NOT THE FULL DATASET
--------------------------------------
This package uses a deliberate curated subset (268 images/class, 15008 total), not
every image in the source dataset. This is intentional: a companion object-
detection annotation notebook (real bounding boxes via GroundingDINO + dual-
CLIP review, review_mode=AI_only_provisional) targets the SAME per-class count,
the same random seed (42), and the same sort-then-shuffle-then-take
selection algorithm, so the classification split here and the detection split
there draw from the same (or very nearly the same -- see caveat below) curated
pool of images. One dataset scale, described once, not two inconsistent ones.
Set PER_CLASS_TARGET = None in the config cell instead to use every valid
image (the full ~129,655-image dataset).

WHAT THIS IS NOT
-----------------
The reference dataset (BengalDeltaFish (Mendeley, DOI 10.17632/ywfx54ktvn.3)) contains real, human-annotated
object-detection bounding boxes in its labels/*.txt files.

The source dataset used here (shamimhasan8/fruits-dataset) has NO bounding-box
annotations -- only folder names as class labels. So the labels/*.txt files in
THIS package contain a classification label only:
  line 1: integer class id (matches data.yaml 'names')
  line 2: '# class_name: <name>' (human-readable comment)
No bounding boxes were fabricated. If you need real object-detection labels for
this dataset, see the companion annotation notebook.

SPLIT METHOD
------------
- Curated selection: up to 268 images/class, 15008 total per class, selected by
  sorting each class's valid images deterministically, shuffling with the
  seed below, then taking the first N -- capped by real per-class availability
  (the smallest source class has 600 images).
- Stratified per class: the curated subset for every one of the 56
  classes was then split independently into train (70%), valid (20%), test
  (10%), then pooled.
- Random seed: 42 (deterministic -- re-running this notebook against
  an unchanged source dataset reproduces the same curated subset and split).
- Images that failed to decode (corrupt or zero-byte files), or that have
  non-standard EXIF orientation or multiple frames, were excluded from the
  candidate pool and logged in skipped_files.csv, never silently dropped.
  This validity criterion matches the companion annotation notebook's audit
  exactly, so both notebooks agree on which images are even eligible before
  the curated subset is drawn.
- Caveat on cross-notebook consistency: matching seed, algorithm, and validity
  criteria make the two notebooks' curated subsets identical or very close to
  it, but this was not re-verified against the exact production run of both
  notebooks on the real 129,655-file dataset -- if you need a hard guarantee,
  diff train.csv/valid.csv/test.csv's source_relative_path columns against the
  annotation notebook's equivalent manifest after both have actually run.

KNOWN CAVEATS CARRIED OVER FROM THE SOURCE DATASET
----------------------------------------------------
These were identified in a prior full audit of this exact Kaggle dataset and
are NOT fixed by this notebook (the source data itself was intentionally left
unmodified, only reorganized):
- Some source class folders contain label ambiguities, e.g. the 'uva' (grape)
  folder includes grapefruit-named files, and the 'pepino' folder mixes
  cucumber and pepino-melon images.
- The source dataset contains some exact-duplicate and near-duplicate images,
  including apparent consecutive video-capture frames. Because this split is a
  per-image stratified random split (not group-aware), near-duplicate images
  could end up in different splits (e.g. one frame in train, a near-identical
  frame in valid). If you need leakage-resistant splits, group by source
  capture/sequence before splitting.
- Source dataset license is shown as unknown on Kaggle; the credited upstream
  original displays Apache 2.0, but that does not automatically resolve
  republication rights. Verify licensing before any public redistribution.

FILES
-----
- data.yaml                 dataset descriptor (see comments inside for caveats)
- README.dataset.txt        this file
- README.labels_format.txt  exact label file format specification
- PROVENANCE.json           machine-readable build metadata (seed, counts, timestamps)
- skipped_files.csv         every file excluded during validation, and why
- train.csv / valid.csv / test.csv   per-split manifest: image, label, class id/name, source path
- train/ valid/ test/       images/ + labels/ folders
