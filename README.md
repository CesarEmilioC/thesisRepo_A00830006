# Paddle Tennis Movement Feedback System

This project addresses the need for accessible, data-driven feedback for **amateur paddle tennis** players. It builds on research in **motion tracking** and **action recognition** to enhance sports performance through a machine learning-based system that analyzes video-captured body movements and provides actionable insights.

At the core of the system is a **pose estimation module** that tracks key movements -- such as the _bandeja_ shot. Video data from both professional and amateur players was collected under controlled conditions, and each frame was annotated to map body joint positions. These mappings were categorized based on the quality of the technique and used to train a supervised recursive model. This model evaluates new player movements by comparing them to ideal movement patterns observed in professionals.

---

## Reproducing the Development Environment

To replicate the development environment on another machine:

1. Clone the repository:
   ```bash
   git clone https://github.com/CesarEmilioC/thesisRepo_A00830006.git
   cd THESISREPO_A00830006
   ```

2. Install dependencies using pip:
   ```bash
   pip install -r requirements.txt
   ```

   The pinned versions target **Python 3.11.9**, **TensorFlow 2.21.0**,
   **Keras 3.14.0**, and **OpenCV 4.9**. The OpenPose-related dependencies
   (`tf_slim`, `tensorpack`, `fire`, `dill`, `slidingwindow`, `msgpack`,
   `pycocotools`) are required only for the `pose` and `analyzeJSON`
   subcommands; all other commands work without them thanks to the lazy
   import + fallback in `Source/main.py`.

   `tf_keras` is also pinned because the LSTM/GRU models in `Source/Models/`
   were trained under Keras 2 and need the Keras 2 compatibility layer to
   load in a Keras 3 environment.

---

## Project Structure

```bash
THESISREPO_A00830006/
|
|-- Coordinates/                    # JSON coordinate files organized by player/part
|   |-- player3/
|   |-- player4/
|   |-- player5/
|   |-- player6/
|   |-- player9/
|   +-- player10/
|
|-- Demo/                           # Google Colab demo notebook and sample files
|   |-- LSTM_Prediction_Demo.ipynb  # Colab notebook for prediction
|   |-- player10_part1_clip22_grade9.mp4   # Sample clip
|   +-- player10_part1_clip22_grade9.json  # Sample coordinates
|
|-- Samples/                        # Sample data for testing and demonstration
|   |-- clipSamples/                # Sample video clips (.mp4)
|   |-- coordinateSamples/          # Sample coordinate files (.json)
|   +-- mosaicSamples/              # One representative .mp4 per quality class (5 clips)
|
|-- Source/
|   |-- main.py                     # CLI entry point
|   |-- config.py                   # Central configuration (constants, paths, hyperparameters)
|   |-- Models/                     # Trained models (auto-named: {model}Model_TestXX_DD-MM-YYYY.h5)
|   |   |-- lstmModel_Test01_06-12-2025.h5
|   |   |-- lstmModel_Test02_02-03-2026.h5
|   |   |-- lstmModel_Test03_23-03-2026.h5
|   |   |-- gruModel_Test01_23-03-2026.h5
|   |   +-- tcnModel_Test01_23-03-2026.h5
|   |-- Modules/
|   |   |-- module_poseEstimation.py  # OpenPose pose estimation + interpolation
|   |   |-- module_data.py             # Shared data loading, preprocessing, evaluation, and analysis
|   |   |-- module_LSTM.py            # Bidirectional LSTM model definition, training, and prediction
|   |   |-- module_GRU.py             # Bidirectional GRU model definition, training, and prediction
|   |   |-- module_TCN.py             # TCN model definition, training, and prediction
|   |   |-- module_grapher.py         # Coordinate visualization, animation, and thesis plot generation
|   |   +-- module_sensitivity.py     # BiLSTM sensitivity analyses (loss x optimizer grid, multi-split)
|   |-- openPoseRequirements/       # TensorFlow-based OpenPose implementation
|   +-- Results/                    # Training experiment outputs (timestamped)
|
|-- docs/                           # Project documentation
|   |-- data_dictionary.md          # JSON format and field descriptions
|   +-- architecture.md             # System pipeline and module responsibilities
|
|-- environment.yml
|-- requirements.txt
|-- LICENSE
+-- README.md
```

### Folder Descriptions

- **Coordinates/** -- Contains JSON coordinate files generated from OpenPose, organized by player and video part. Each file stores pelvis, left shoulder, right elbow, and right wrist coordinates with metadata.
- **[Samples/](https://github.com/CesarEmilioC/thesisRepo_A00830006/tree/main/Samples)** -- Contains 10 sample clips and their corresponding coordinate JSONs for testing and demonstration purposes. These samples cover different players and grade levels, and can be used to test pose estimation, visualization, and prediction without needing access to the full video dataset.
  - `clipSamples/`: 10 sample video clips (.mp4) of _bandeja_ shots from players 3, 5, and 10 with grades ranging from 2 to 9.
  - `coordinateSamples/`: Corresponding JSON coordinate files generated by the pose estimation pipeline for each sample clip.
  - `mosaicSamples/`: Five video clips (one per quality class: grades 1, 3, 5, 8, 9) used to build the dataset mosaic figure in the thesis. Lets `thesisMosaic` run without needing access to the full `Videos/Clips/` dataset on OneDrive.
- **Source/config.py** -- Central configuration file containing all constants, file paths, OpenPose keypoint indices, hyperparameters for all models (LSTM, GRU, TCN), and visualization settings. All magic numbers are defined here.
- **Source/Modules/** -- Contains Python modules for pose estimation, shared data handling (`module_data.py`), model training/testing (LSTM, GRU, TCN), and data visualization.
- **Source/Models/** -- Stores the trained models (`lstm_model.h5`, `gru_model.h5`, `tcn_model.h5`).
- **Source/main.py** -- CLI entry point that manages pose extraction, analysis, model training, and prediction.
- **docs/** -- Detailed project documentation including data dictionary and architecture overview.

---

## Documentation

Detailed documentation is available in the `docs/` directory:

- **[Data Dictionary](docs/data_dictionary.md)** -- Complete description of the JSON coordinate file format, metadata fields, coordinate system, grade scale, interpolation method, and OpenPose keypoint indices.
- **[Architecture](docs/architecture.md)** -- System pipeline overview, module responsibilities, data flow, and step-by-step guide for running each part of the code.

---

## Video Dataset (Independent from GitHub Repository)

The **Videos** folder is hosted independently on OneDrive (not tracked in Git).
It contains the raw recordings, pre-cut clips organized by player and part, and the JSON timestamp files used to generate clips.

Dataset link:
https://tecmx-my.sharepoint.com/:f:/g/personal/a00830006_tec_mx/IgDrzrId9pYeRJfgIrZXenPVAYbG_e8cPavR2xEUSQMTo8I?e=5Mb5hU

### Video Folder Structure

The dataset covers **6 players** (IDs: 3, 4, 5, 6, 9, 10). Each player has one or
two recording sessions (`partM`); each part is split into individual _bandeja_
clips named `playerN_partM_clipK_gradeG.mp4`.

```bash
Videos/
|-- Original Videos/                  # Full uncut recordings per player
|   |-- player3/
|   |   |-- player3_part1.mp4
|   |   +-- player3_part2.mp4
|   |-- player4/
|   |   +-- player4_part1.mp4
|   |-- player5/
|   |   |-- player5_part1.mp4
|   |   +-- player5_part2.mp4
|   |-- player6/
|   |   |-- player6_part1.mp4
|   |   +-- player6_part2.mp4
|   |-- player9/
|   |   |-- player9_part1.mp4
|   |   +-- player9_part2.mp4
|   +-- player10/
|       +-- player10_part1.mp4
|
|-- Clips/                            # Pre-cut individual bandeja shots
|   |-- player3/
|   |   |-- part1/
|   |   |   |-- player3_part1_clip1_grade2.mp4
|   |   |   +-- ...
|   |   +-- part2/
|   +-- ...                           # player4..player10 follow the same scheme
|
|-- Original Videos Cuts/             # JSON files with timestamp cuts per video
|   |-- player3/
|   |   |-- player3_part1.json
|   |   +-- player3_part2.json
|   +-- ...
|
|-- Acuerdos Uso de Datos/            # Signed data-use consent forms per player
|   |-- Acuerdo_<Player>.md           # consent template
|   +-- Acuerdo_<Player>_firmado.pdf  # signed copy
|
|-- createClips.py                    # Script that cuts original videos into clips
+-- playersSample_trainingData.xlsx   # Grade labels spreadsheet (1-10 per clip)
```

> **Note:** `Videos/` is hosted on OneDrive and is **not tracked in Git**. The
> path on disk contains a non-ASCII character (`Maestría`) that TensorFlow's
> C++ file I/O cannot read directly; models are copied to a temp dir before
> loading via `safe_model_path()` in `Source/config.py`.

---

## Running the Code

The repository provides a command-line tool (`main.py`) with multiple modules to perform all key operations: pose estimation, visualization, animation, training, prediction, and data validation.

### General Command Structure

All commands follow the same syntax:

```bash
cd Source
python main.py <command> [arguments]
```

Run without arguments to display available options:

```bash
python main.py --help
```

---

### 1. Pose Estimation with OpenPose

Extract body joint coordinates from pre-recorded video files. The system extracts **4 keypoints**: pelvis, left shoulder, right elbow, and right wrist using the Body-25 OpenPose model.

**From a single video:**

```bash
cd Source
python main.py pose --video "../Samples/clipSamples/player3_part1_clip1_grade2.mp4"
```

**From an entire folder of videos:**

```bash
cd Source
python main.py pose --directory "../Videos/Clips/player10/part1"
```

Arguments:
- `--video`: Path to a single video file (.mp4).
- `--directory`: Path to a folder containing multiple .mp4 files.
- `--model`: OpenPose model type (`mobilenet_thin`, `cmu`, etc.). Default: `mobilenet_thin`.
- `--show-video`: Display the video window during processing.
- `--show-process`: Print pose estimation details during processing.
- `--resize`: Input resolution for OpenPose (e.g., `'432x368'`). Default: native resolution.
- `--resize-out-ratio`: Upsample ratio for OpenPose inference. Default: `4.0`.
- `--output-dir`: Directory where the JSON (and optional mosaic) is saved. When provided, the output is written **flat** (no `player{N}/part{M}` subfolders). Default: `../Coordinates/player{N}/part{M}/`.
- `--save-frames-mosaic`: Save a mosaic figure with up to 5 evenly-spaced frames where all 4 joints (pelvis, left shoulder, right elbow, right wrist) were simultaneously detected. Includes a color legend per joint. Saved alongside the JSON as `{clip_name}_frames_mosaic.png`.

> **CLI conventions:** all multi-word flags use **kebab-case** (dashes), e.g. `--show-video`, `--model-path`, `--thesis-dir`, `--clips-dir`, `--coords-dir`, `--out-dir`, `--output-dir`, `--save-frames-mosaic`. argparse maps these to `args.show_video`, `args.model_path`, etc. internally.

Output: JSON coordinate files saved to `Coordinates/player{N}/part{M}/` (subdirectories are created automatically), unless `--output-dir` overrides the destination.

#### Skip Existing Files

When processing a directory, the system checks if a JSON coordinate file already exists for each clip. If found, the clip is skipped with a `[SKIP]` message, avoiding redundant processing. This means you can safely re-run pose estimation on a directory to process only the missing clips (e.g., after an interruption).

#### Memory Optimization

When processing a directory of videos, the OpenPose model is initialized **once** and reused for all clips. This prevents memory accumulation (OOM errors) that would otherwise occur when re-initializing TensorFlow for each clip. If an individual clip fails, processing continues with the remaining clips and a summary is printed at the end.

#### Interpolation of Missing Keypoints

When OpenPose fails to detect a keypoint in a frame (e.g., the shoulder is occluded), the system records `NaN` for that keypoint and continues processing. After all frames are processed, missing values are filled using **linear interpolation** between the nearest valid detections.

Requirements for interpolation:
- The **pelvis must be detected** in the frame (pelvis is the reference point; frames without pelvis are discarded entirely).
- At least **2 valid detections** of the missing keypoint must exist across the clip for interpolation to work.

This approach produces more complete and continuous coordinate sequences compared to discarding frames with any missing keypoint. The number of interpolated keypoint-frames is recorded in the JSON metadata field `interpolated_frames`.

---

### 2. Plot Coordinates (Movement Visualization)

Generates trajectory and temporal plots from JSON coordinate data. Supports both 3-keypoint (legacy) and 4-keypoint (with shoulder) JSON formats.

```bash
cd Source
python main.py plot --file "../Samples/coordinateSamples/player3_part1_clip1_grade2.json" --type all
```

Plot types available:
- `original`: Absolute pixel coordinates (pelvis + wrist + elbow + shoulder trajectories).
- `relative`: Coordinates relative to pelvis (isolates arm movement).
- `temporal`: Joint position evolution over time (X and Y separately).
- `3d`: 3D spatial trajectory (X, Y, Time).
- `all`: Generates all plot types.

---

### 3. Animate Movement

Creates an animation of the detected movement sequence showing pelvis, shoulder, elbow, and wrist motion. When shoulder data is available, the animation draws the complete kinematic chain: Pelvis -> Shoulder -> Elbow -> Wrist.

```bash
cd Source
python main.py animate --file "../Samples/coordinateSamples/player3_part1_clip1_grade2.json"
```

---

### 4. Train LSTM Model

Trains the Bidirectional LSTM network using all player coordinate data.

```bash
cd Source
python main.py trainLSTM --directory "../Coordinates"
```

Arguments:
- `--directory` (required): Path to directory containing JSON coordinate files.

The test number and model filename are auto-detected by scanning existing results and model folders. For example, if `LSTM_Test03` exists, the next run creates `LSTM_Test04`, and the model is saved as `lstmModel_Test04_DD-MM-YYYY.h5`.

#### LSTM Training Results

Each training run creates a timestamped folder inside `Results/` with the format `{Model}_{RunName}_{Date}`:

```bash
Results/
|-- LSTM_Test03_23-03-26/
|   |-- training_history.json       # Loss and accuracy values for each epoch
|   |-- learning_curves.png         # Training/validation loss and accuracy plots
|   |-- confusion_matrix.png        # Confusion matrix on the test set
|   |-- class_distribution.png      # True vs predicted class histogram
|   |-- classification_report.txt   # Precision, recall, and F1-score summary
|   +-- lstmModel_Test03_23-03-2026.h5  # Copy of the trained model for reproducibility
|-- GRU_Test01_23-03-26/
|   +-- (same structure)
+-- TCN_Test03_23-03-26/
    +-- (same structure)
```

#### LSTM Architecture

The model uses a Bidirectional LSTM architecture with L2 regularization:
- Input: Sequences of 90 frames x 8 features (pelvis + shoulder_rel + elbow_rel + wrist_rel, 2D coordinates each)
- BatchNormalization -> BiLSTM(64, L2) -> Dropout(0.40) -> BiLSTM(32, L2) -> Dropout(0.35)
- Dense(32, relu, L2) -> BatchNormalization -> Dense(5, softmax)
- Optimizer: Adam with ReduceLROnPlateau | Loss: Sparse Categorical Crossentropy
- Early stopping: patience=15 | Data augmentation: Gaussian noise (factor=2)
- Class weights: Balanced (computed automatically to handle class imbalance)

#### 5-Class Classification

Grades (1-10) are mapped to 5 quality classes for classification:

| Grade | Class | Label      |
|-------|-------|------------|
| 1-2   | 0     | Very Low   |
| 3-4   | 1     | Low        |
| 5-6   | 2     | Medium     |
| 7-8   | 3     | High       |
| 9-10  | 4     | Excellent  |

#### Normalization

Each clip is independently normalized using per-feature zero-mean, unit-variance normalization. The same normalization is applied during both training and inference via the shared `normalize_sequence()` function.

#### Backward Compatibility

The LSTM module supports both 3-keypoint (6 features) and 4-keypoint (8 features) JSON formats. When loading older JSONs without shoulder data, a warning is printed and the sequence is loaded with 6 features. However, a model trained on 8-feature data cannot be used to predict 6-feature clips and vice versa.

---

### 5. Predict Clip Quality Class (LSTM Inference)

Predicts the quality class of a clip using the trained LSTM model.

```bash
cd Source
python main.py predictLSTM --file "../Samples/coordinateSamples/player3_part1_clip1_grade2.json"
```

Output: Predicted class (0-4) with label (e.g., "High") printed to the console.

---

### 6. Train GRU Model

Trains the Bidirectional GRU network as a comparative baseline. The GRU simplifies the LSTM by merging the forget and input gates into a single update gate, resulting in fewer parameters.

```bash
cd Source
python main.py trainGRU --directory "../Coordinates"
```

#### GRU Architecture

- Input: Sequences of 90 frames x 8 features
- BatchNormalization -> BiGRU(64, L2) -> Dropout(0.40) -> BiGRU(32, L2) -> Dropout(0.35)
- Dense(32, relu, L2) -> BatchNormalization -> Dense(5, softmax)
- Same training pipeline as LSTM (augmentation, class weights, LR scheduling)

---

### 7. Predict Clip Quality (GRU Inference)

```bash
cd Source
python main.py predictGRU --file "../Samples/coordinateSamples/player3_part1_clip1_grade2.json"
```

---

### 8. Train TCN Model

Trains a Temporal Convolutional Network (TCN) as a non-recurrent baseline. TCNs use dilated causal convolutions to capture long-range temporal dependencies without recurrence, offering parallelizable training.

```bash
cd Source
python main.py trainTCN --directory "../Coordinates"
```

#### TCN Architecture

- Input: Sequences of 90 frames x 8 features
- BatchNormalization -> Conv1D(64, kernel=3, dilation=1, causal) -> BN -> Dropout(0.40)
- -> Conv1D(64, kernel=3, dilation=2, causal) -> BN -> Dropout(0.40)
- -> Conv1D(64, kernel=3, dilation=4, causal) -> BN -> Dropout(0.40)
- GlobalAveragePooling1D -> Dense(32, relu) -> Dropout(0.40) -> Dense(5, softmax)

---

### 9. Predict Clip Quality (TCN Inference)

```bash
cd Source
python main.py predictTCN --file "../Samples/coordinateSamples/player3_part1_clip1_grade2.json"
```

---

### 10. Count Clips per Grade

Counts how many clips exist per grade label across the dataset. Shows both the raw grade distribution (1-10) and the 5-class distribution.

```bash
cd Source
python main.py countGrades --directory "../Coordinates"
```

---

### 11. Analyze JSON Validity

Computes the proportion of valid frames (frames where the pelvis was detected) relative to total video frames.

```bash
cd Source
python main.py analyzeJSON --directory "../Coordinates"
```

Output: Percentage summary of valid frame data per JSON and the overall mean.

---

### 12. Thesis Artifact Commands

The following commands regenerate all publication-ready figures and statistics from saved training artifacts — **no retraining required**. All outputs are written to the thesis document folder (`../FinalThesis_CesarCastano_A00830006/`).

**Regenerate all 15 experiment plots** (learning curves, confusion matrix, class distribution):
```bash
cd Source
python main.py regenPlots --directory "../Coordinates"
```

**Generate dataset-wide class distribution histogram:**
```bash
python main.py labelDist --directory "../Coordinates"
```

**Compute Spearman rank correlation for the 3 final models:**
```bash
python main.py spearman --directory "../Coordinates"
```

**Generate system output comparison figure (low vs high quality execution):**
```bash
python main.py sysOutput --directory "../Coordinates"
```

**Report dataset statistics (clips per player, class, and grade):**
```bash
python main.py datasetStats --directory "../Coordinates"
```

All five commands accept an optional `--thesis-dir` argument to override the default thesis folder path.

**Requirements:** `tf_keras` must be installed (`pip install tf_keras`) to load LSTM and GRU models saved in Keras 2 format.

---

### 13. Thesis Visualization Commands

These commands generate publication-ready figures for the thesis Dataset and Methodology sections directly from the coordinate data and video clips — no model loading required.

**Generate the dataset mosaic** (5 quality classes × 2 columns: video frame + joint trajectories):
```bash
cd Source
python main.py thesisMosaic \
  --clips-dir "../Samples/mosaicSamples" \
  --coords-dir "../Coordinates"
```
`Samples/mosaicSamples/` ships one clip per quality class (grades 1, 3, 5, 8, 9), which is everything `thesisMosaic` needs to reproduce the thesis figure without access to the full `Videos/Clips/` folder on OneDrive. Point `--clips-dir` at the full folder if you want to pick different representatives.

Output: `Images/Experimentation/dataset_mosaic.png` — a 5-row × 2-column figure. The left column shows a representative video frame for each quality class at its natural aspect ratio (no stretching); the right column shows the vertical joint displacements (wrist, elbow, shoulder) relative to the pelvis over the clip's frames. All frame annotations include the clip filename, player ID, and grade.

**Generate labeled trajectory figures** for Very Low, Medium, and Excellent representative clips:
```bash
cd Source
python main.py thesisTrajectories --coords-dir "../Coordinates"
```
Outputs (saved to `Images/Methodology/`):
- `trajectory_temporal_{clip_name}.png` — X/Y over frame for wrist, elbow, and shoulder (all relative to pelvis). One file per clip.
- `trajectory_3d_{clip_name}.png` — 3D trajectory (X displacement from pelvis, Y displacement from pelvis, frame number). One file per clip.
- `trajectory_wrist_comparison_{vl}_vs_{exc}.png` — normalized right-wrist Y overlay comparing Very Low vs Excellent execution.
- `joint_trajectories_{clip_name}.png` — 2×2 panel showing X/Y over frame for all 4 joints (pelvis in absolute coordinates; shoulder, elbow, wrist as displacements from pelvis).

All figures include the full clip filename in the title so they can be identified unambiguously in the thesis document.

**Save an animated GIF** of the kinematic chain for any clip:
```bash
cd Source
python main.py saveAnimation \
  --file "../Coordinates/player10/part1/player10_part1_clip12_grade9.json"
```
Output: `{clip_name}_animation.gif` saved to `Images/Methodology/` by default. The animation shows the Pelvis → Shoulder → Elbow → Wrist kinematic chain with motion trails, at a reduced playback speed (controlled by `ANIMATION_PLAYBACK_SPEED` in `config.py`). Requires `Pillow` (`pip install Pillow`).

All three commands accept an optional `--thesis-dir` argument to override the default thesis folder path. `thesisMosaic` additionally accepts `--clips-dir` (required, path to the video clips folder outside the repo).

---

### 14. BiLSTM Sensitivity Analyses

These commands re-train the BiLSTM under controlled perturbations of the
training recipe, holding everything else (architecture, augmentation,
class weights, ReduceLROnPlateau, early stopping, seed) identical to
`LSTM_Test03`. They are designed to quantify how robust the final
result is to two specific design choices and to feed two ready-to-paste
artifacts into the thesis defense.

**Loss × Optimizer 2×2 grid** — runs four BiLSTM trainings:

| Run id        | Loss                              | Optimizer          |
|---------------|-----------------------------------|--------------------|
| `A_xent_adam` | sparse categorical cross-entropy  | Adam (baseline)    |
| `B_mse_adam`  | MSE on one-hot targets            | Adam               |
| `C_xent_sgd`  | sparse categorical cross-entropy  | SGD (momentum 0.9) |
| `D_mse_sgd`   | MSE on one-hot targets            | SGD (momentum 0.9) |

```bash
cd Source
python main.py runSensitivity --directory "../Coordinates"
```

The MSE variants keep the 5-unit softmax output (architecture identical
to the baseline) and use one-hot encoded labels, so only the loss
function differs across the grid. Class weights from the baseline are
applied as `sample_weight` derived from
`compute_class_weight('balanced')`, which is mathematically equivalent
to the `class_weight=` dict used by `trainLSTM`.

Outputs (`Source/Results/SensitivityAnalysis/`):

```
SensitivityAnalysis/
|-- A_xent_adam/  +-- B_mse_adam/  +-- C_xent_sgd/  +-- D_mse_sgd/
|       |-- lstm_model.h5                # the trained BiLSTM for this run
|       |-- learning_curves.png
|       |-- confusion_matrix.png
|       |-- class_distribution.png
|       |-- classification_report.json   # precision/recall/f1 per class + macro/weighted
|       |-- metrics.json                 # accuracy, macro_f1, weighted_f1, spearman_rho, p_value
|       +-- history.json                 # loss/val_loss/accuracy/val_accuracy per epoch
|-- learning_curves_overlay.png          # 4 val_loss curves superposed
+-- summary.csv                          # one row per run
```

The best run (by accuracy, tiebreak macro F1 then Spearman ρ) is auto-copied to `Source/Models/lstmModel_Sens_<run_id>_<DD-MM-YYYY>.h5` so it can be loaded with `predictLSTM --model-path …` like any other trained BiLSTM.

**Multi-split analysis** — repeats the BiLSTM training across train
fractions `[0.5, 0.6, 0.7, 0.8, 0.9]` with cross-entropy + Adam (the
baseline recipe), keeping the stratified split and the same seed:

```bash
cd Source
python main.py runSplitAnalysis --directory "../Coordinates"
```

Outputs (`Source/Results/SplitAnalysis/`):

```
SplitAnalysis/
|-- 0.5/  +-- 0.6/  +-- 0.7/  +-- 0.8/  +-- 0.9/
|       +-- (same seven artifacts as the grid runs above, including lstm_model.h5)
|-- summary.csv          # train_frac, n_train, n_test, accuracy, macro_f1, spearman_rho, p_value
+-- trend_plot.png       # accuracy and macro F1 vs train fraction
```

The best fraction (by accuracy, tiebreak macro F1 then Spearman ρ) is auto-copied to `Source/Models/lstmModel_Split<NN>_<DD-MM-YYYY>.h5` (e.g. `lstmModel_Split60_…h5` if `train_frac=0.6` wins).

Both commands take the same `--directory` argument as `trainLSTM` and
do not touch the GRU/TCN trainers.

---

## Model Comparison Results

The following table compares the performance of all three models trained on the same dataset (484 clips, 5-class classification). All models use data augmentation (Gaussian noise, factor=2), balanced class weights, L2 regularization, and ReduceLROnPlateau.

### Latest Results (2026-03-23) -- 484 clips, 5 classes

| Model | Test | Date | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Spearman ρ |
|-------|------|------|----------|-----------------|--------------|----------|-------------|------------|
| **LSTM (Bidirectional)** | Test03 | 2026-03-23 | **29.9%** | 0.222 | 0.228 | 0.225 | **0.295** | 0.03 (p=0.764) |
| **TCN** | Test01 | 2026-03-23 | **29.9%** | **0.234** | **0.249** | **0.237** | **0.295** | **0.14** (p=0.179) |
| GRU (Bidirectional) | Test01 | 2026-03-23 | 26.8% | 0.210 | 0.224 | 0.214 | 0.261 | 0.12 (p=0.255) |

### LSTM Historical Results

| Test | Date | Accuracy | Macro F1 | Weighted F1 | Notes |
|------|------|----------|----------|-------------|-------|
| Test01 | 2025-12-06 | 16.1% | 0.090 | 0.141 | Early baseline (10-class, 6 features, no shoulder) |
| Test02 | 2026-03-02 | 24.7% | 0.229 | 0.255 | Pre-improvement baseline (BiLSTM 128/64, no augmentation) |
| Test03 | 2026-03-23 | 29.9% | 0.225 | 0.295 | With L2 regularization, data augmentation, LR scheduling |

### Dataset Summary

| Metric | Value |
|--------|-------|
| Total clips | 484 |
| Players | 6 (IDs: 3, 4, 5, 6, 9, 10) |
| Very Low (grades 1-2) | 40 clips |
| Low (grades 3-4) | 74 clips |
| Medium (grades 5-6) | 132 clips |
| High (grades 7-8) | 175 clips |
| Excellent (grades 9-10) | 63 clips |
| Valid frame ratio | 100% (all frames captured by pose estimator) |

### Analysis

- The **LSTM** and **TCN** achieve comparable accuracy (29.9%), but the TCN shows slightly better macro F1 (0.237 vs 0.225) and higher Spearman ordinal correlation (ρ=0.14 vs ρ=0.03), indicating that TCN predictions are more aligned with the ordinal structure of the quality scale.
- The **GRU** underperforms both alternatives (26.8%), suggesting that its simplified gating mechanism loses relevant temporal information for this task.
- The low Spearman ρ values for all three models indicate that predictions are only weakly correlated with the true ordinal rank, consistent with the low classification accuracy. This is expected given the small dataset size (484 clips).
- All models show significant overfitting (training accuracy >99% vs test ~30%). Expanding the dataset is the most impactful path to improved generalization.
- The **LSTM** remains the primary model for this thesis, supported by its theoretical suitability for capturing long-range dependencies across 90-frame sequences (as detailed in the Theoretical Framework chapter). The TCN and GRU serve as comparative baselines to validate this architectural choice.

---

## Try the Model (Google Colab)

You can test the trained LSTM model directly from your browser using the Google Colab notebook, without any local installation required.

The notebook and sample files are available in the [`Demo/`](Demo/) folder of this repository and in the [Google Drive folder](https://drive.google.com/drive/folders/1LStXaGp1fYJ3CNZ6U2wq2PhOjvOiygL_?usp=sharing).

Contents:
- `LSTM_Prediction_Demo.ipynb` -- The Colab notebook with step-by-step instructions
- `player10_part1_clip22_grade9.mp4` -- A sample video clip
- `player10_part1_clip22_grade9.json` -- The corresponding coordinate file

The trained model is downloaded automatically from this repository when running the notebook (no Google Drive setup needed).

### How to use it

1. Open `Demo/LSTM_Prediction_Demo.ipynb` in [Google Colab](https://colab.research.google.com/) (File → Upload notebook, or open directly from GitHub)
2. Run all cells in order. The notebook will:
   - Download the trained LSTM model from this repository
   - Run a prediction on a sample JSON file
3. To test with your own data:
   - **Option A:** Run the sample prediction (automatically downloads a JSON from this repo)
   - **Option B:** Upload your own JSON coordinate file using the upload cell

### Don't have a JSON file?

If you only have a video clip, you need to extract coordinates first using the pose estimation pipeline. Clone this repository and follow the [Pose Estimation instructions](#1-pose-estimation-with-openpose) to generate the JSON from your video.

---

## Configuration

All configurable parameters are centralized in `Source/config.py`:

| Section | Examples |
|---------|----------|
| **Paths** | `COORDINATES_DIR`, `RESULTS_DIR`, `MODELS_DIR` |
| **OpenPose Keypoints** | `KEYPOINT_PELVIS=8`, `KEYPOINT_LEFT_SHOULDER=5`, `KEYPOINT_RIGHT_ELBOW=3`, `KEYPOINT_RIGHT_WRIST=4` |
| **JSON Field Names** | `FIELD_PELVIS`, `FIELD_SHOULDER_ORIGINAL`, `FIELD_ELBOW_ORIGINAL`, `FIELD_WRIST_RELATIVE`, etc. |
| **Shared Hyperparameters** | `MAX_SEQUENCE_LENGTH=90`, `NUM_FEATURES=8`, `NUM_CLASSES=5`, `EPOCHS=100`, `L2_REGULARIZATION=1e-4`, `AUGMENTATION_FACTOR=2` |
| **LSTM Hyperparameters** | `LSTM_UNITS_L1=64`, `LSTM_UNITS_L2=32`, `DROPOUT_L1=0.40`, `DROPOUT_L2=0.35`, `DENSE_UNITS=32` |
| **GRU Hyperparameters** | `GRU_UNITS_L1=64`, `GRU_UNITS_L2=32`, `GRU_DROPOUT_L1=0.40`, `GRU_DROPOUT_L2=0.35` |
| **TCN Hyperparameters** | `TCN_FILTERS=64`, `TCN_KERNEL_SIZE=3`, `TCN_DILATIONS=[1,2,4]`, `TCN_DROPOUT=0.40` |
| **Classification** | `CLASS_LABELS`, `grade_to_class()` |
| **Visualization** | `ANIMATION_PLAYBACK_SPEED=0.2`, `COLORMAP_RANGE_START=0.3` |

To modify any parameter (e.g., change the LSTM architecture or max sequence length), edit `config.py` instead of searching through module code.

---

## Troubleshooting

| Error | Cause | Solution |
|-------|-------|----------|
| `ModuleNotFoundError: No module named 'tf_slim'` | Missing TensorFlow Slim dependency | `pip install tf-slim` |
| `[ERROR] Video file not found: ...` | Invalid video path | Check the path is correct and the file exists |
| `[ERROR] No valid sequences loaded` | Empty or corrupted JSON files in directory | Run `analyzeJSON` to check data quality |
| `[ERROR] Model file not found: ...` | No trained model at the specified path | Train a model first with `trainLSTM`, `trainGRU`, or `trainTCN` |
| `[WARNING] Skipping empty sequence: ...` | JSON file has no valid frames | Re-run pose estimation or remove the file |
| `[WARNING] No shoulder data in ...` | Older 3-keypoint JSON format | Re-run pose estimation to generate 4-keypoint data |
| `[WARNING] No pelvis detections in ...` | OpenPose failed to detect pelvis in all frames | Check video quality or camera angle |

---

## Authors

**Cesar Emilio Castano Marin**
Thesis Student
Computer Science Master's -- Tecnologico de Monterrey

**Marcial Roberto Leyva Fernandez**
Thesis Advisor
School of Engineering and Sciences -- Tecnologico de Monterrey
