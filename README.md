# AI Face NeurIPS

Pipeline used for the NeurIPS 2025: Fairness in AI Face Detection Challenge. It contains data preparation utilities, MobileNetV2-based training scripts, and multiple inference paths (including the Effort CLIP-L/14 backbone) to produce `submitted_scores.txt` files for leaderboard submission.

## Repository Layout

- `src/data/`: Lightweight PyTorch dataset wrappers + transforms.
- `src/model/`: Model definitions (currently the Effort CLIP detector).
- `src/weights/`: Drop downloaded checkpoints here (see link inside the folder).
- `train_mobilenetv2_387005.py` / `train_mobilenetv2_398021.py`: Training entry points with slightly different augmentation/logging setups.
- `generate_submission_*.py`: Scripts that load trained checkpoints and write out submission files.
- `dataset/`: Expect CSV split definitions and the image folders (`Dataset/Train`, `Dataset/Validation`, `Dataset/Test`).
- `environment.yml`: Conda spec for reproducible environments.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate ai_face_neurips
```

The environment targets Python 3.8 and installs PyTorch 2.4 (CUDA 12), torchvision 0.19, transformers 4.46, pandas 2.0, scikit-learn 1.3, and AIM for experiment tracking. If you are on a different CUDA version, adjust `torch`, `torchvision`, and `torchaudio` accordingly.

## Data Preparation

1. Place the kaggle images under `dataset/Dataset/` mirroring:
   ```
   dataset/Dataset/
     ├── Train/
     ├── Validation/
     └── Test/
   ```
2. Place the competition dataset in the ```dataset/``` directory.
3.  For inference you also need `dataset/testset_annotations.csv`, containing the test image paths supplied by the organizers.

## Pretrained Weights

- Place any downloaded checkpoints into `src/weights/`. The Effort detector expects `effort_clip_L14_trainOn_FaceForensic.pth`.
- A Google Drive link with original weights is listed in `src/weights/readme.md`.
- The Effort model will download the CLIP ViT-L/14 backbone from Hugging Face (`openai/clip-vit-large-patch14`) on first run; make sure your environment can reach the model hub or cache it manually.

## Training

Both training scripts share the same CLI surface (model choice, batch size, epochs, etc.) and expect CUDA availability for the default `num_workers`.

Example (baseline MobileNetV2 without augmentation):

```bash
python train_mobilenetv2_387005.py \
  --model mobilenet_v2 \
  --batch_size 256 \
  --epochs 30 \
  --loss_function CrossEntropyLoss \
  --augment False \
  --pretrained no \
  --train_path dataset/simple
```

The `398021` variant adds richer YCbCr-based augmentation, Gaussian noise, and tracks metrics with [AIM](https://aimstack.io/):

```bash
python train_mobilenetv2_398021.py \
  --model mobilenet_v2 \
  --batch_size 256 \
  --epochs 20 \
  --loss_function CrossEntropyLoss \
  --augment True \
  --pretrained no \
  --train_path dataset/combined
```

Outputs are written under `models/<model>_<loss>_lr.../`, including intermediate checkpoints, the best-performing weights, and `training_metrics.csv`.

## Inference & Submission

### Effort CLIP Detector

Produces submission scores using the CLIP-based Effort detector:

```bash
python generate_submission_effort.py
```

The script reads `dataset/testset_annotations.csv`, loads the Effort checkpoint from `src/weights/effort_clip_L14_trainOn_FaceForensic.pth`, and saves `submitted_scores.txt` (tab-separated `<relative_path>\t<score>`).

### MobileNet / MaxViT Pipelines

Two additional scripts (`generate_submission_387005.py` and `generate_submission_398021.py`) assume you trained a MobileNet/MaxViT head and saved `best_mobilenet_v2_model.pth` inside a model directory. Before running, update:

- `model_path` (folder with your checkpoint)
- `test_folder` (defaults to `/media/Datasets/AI_Face_imagesV2/ai_face_competition_testset/`)

Then execute:

```bash
python generate_submission_398021.py
```

Both scripts produce a `submitted_scores.txt` file inside `submission_outputs/`.

### Ensemble Submission

`generate_submission_ensemble.py` combines multiple individual submissions via majority vote.

1. Export per-model prediction files (tab separated `<relative_path>\t<probability>`).
2. Update the `prediction_files` list inside `generate_submission_ensemble.py` so it points to your saved files.
3. Run:

   ```bash
   python generate_submission_ensemble.py
   ```

The script thresholds each probability at 0.5, performs a majority vote, and writes `submitted_scores_ensemble.txt`.

## Experiment Tracking

`train_mobilenetv2_398021.py` integrates with AIM. Initialize an AIM repo (or reuse the default directory) to visualize metrics:

```bash
aim init
aim up  # optional UI server
```

## Tips

- Memory: Reduce `batch_size` or `num_workers` when training on GPUs with <24 GB VRAM.
- Data paths: absolute paths eliminate issues when CSVs are generated outside the repository.
- Determinism: `train_mobilenetv2_398021.py` seeds NumPy, Python, and PyTorch for reproducibility.
