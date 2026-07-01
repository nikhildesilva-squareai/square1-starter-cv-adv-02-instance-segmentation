# Instance Segmentation & Counting System — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Computer Vision Advanced · Project 2.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) and is the **same standardized dataset every learner uses** — so results are comparable. It is 100% synthetic and Square 1-owned (no third-party or personal data). You can also download it as a single file from the project page on Square 1.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Instance Segmentation & Counting System — starter

Starter for Square 1 AI **Advanced Computer Vision · Project 2**. Segment and count every instance in a scene.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data
Download the dataset from your project page (Resources → Dataset) into `data/`.
You should have `data/images/`, `data/masks/`, and `data/annotations.csv`.

## Your task
Three tests define the contract — they fail until you implement the stubs in `segment/data.py`, `segment/model.py`, and `segment/metrics.py`:
```bash
pytest -q
python run.py
```
Pipeline: `load_dataset` (images + masks + annotations) → `create_model` (fine-tune Mask R-CNN) → train loop → `predict_instances` → `compute_map` (mAP@0.5 and @0.75). Aim for **mAP@0.5 > 0.50** on the synthetic data, then visualise results and write up failure modes.

Full brief, rubric, and references are on your Square 1 project page. MIT licensed.
