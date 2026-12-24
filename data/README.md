# `data/` — Dataset & Frozen Split Directory

Place local datasets and split definitions under this directory.

- Raw datasets and large binaries are **ignored by `.gitignore`** so they are never pushed to GitHub or uploaded to MLflow.
- Frozen train/val/test split manifests live in `data/splits/`. To avoid accidentally committing sensitive sample IDs, `data/splits/*` is ignored by default (only `.gitkeep` is tracked). For public, non-sensitive split manifests or generation scripts you want to version-control, stage them explicitly with `git add -f data/splits/<file>`.
- Always compute full split digests using `compute_split_digest(train_ids, val_ids, test_ids)` so every comparison is anchored to the exact same partition.
- Never place sensitive patient records, credentials, or private keys in logs or MLflow artifacts.
