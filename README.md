# Emotion Recognition Using Facial Expressions and Speech

MSc Artificial Intelligence dissertation project investigating emotion recognition from **facial expressions and speech**, using the [MELD dataset](https://affective-meld.github.io/).

The research examines how audio and visual information can be represented and evaluated, with particular attention to **class imbalance**, **visual data quality**, and the challenges of combining modalities. The repository is being developed incrementally; **a trained audio–visual fusion model has not yet been implemented**.

## Project overview

- **Dataset:** MELD (Multimodal EmotionLines Dataset)
- **Emotion classes:** anger, disgust, fear, joy, neutral, sadness, surprise
- **Audio baseline:** 13 MFCC coefficients summarised by their means and standard deviations (26 features per utterance), classified using Random Forest and Support Vector Machine (SVM)
- **Visual processing:** frame extraction, RetinaFace face detection, quality screening, and exploratory pretrained ResNet-18 embeddings
- **Demonstrations (local development):** separate audio and facial-expression predictions using Streamlit; these are **not** a trained multimodal fusion model

## Repository structure

```text
.
├── data/                    # Local MELD videos, annotations, and processed data (not tracked)
├── models/                  # Saved trained model files (not tracked)
├── notebooks/               # Exploratory data analysis
├── reports/                 # Small experiment summaries and evaluation outputs
│   ├── cleaning/
│   ├── figures/
│   ├── model_evaluation/
│   ├── preprocessing/
│   └── validation/
├── src/
│   ├── cleaning/            # Dataset cleaning
│   ├── demo/                # Local demo applications; added to GitHub in later commits
│   ├── models/              # Audio model training and evaluation
│   ├── preprocessing/       # Audio and visual preprocessing
│   └── validation/          # Annotation and media validation
└── README.md
```

> **Note:** Some folders and scripts shown above exist only in the active development workspace and may not appear in GitHub until their corresponding commits are published.

## Progress

| Component | Current status |
| --- | --- |
| MELD exploration, validation, and cleaning | Completed |
| Audio extraction and 26 MFCC-derived features | Completed |
| Random Forest and SVM audio baselines | Trained and evaluated |
| Video frame extraction and initial face detection | Implemented |
| Resumable RetinaFace detection and face-quality screening | Implemented locally; being prepared for version control |
| Pretrained ResNet-18 visual feature extraction | Exploratory features extracted locally |
| Visual-only emotion classifier | Not yet trained and evaluated |
| Trained audio–visual fusion model | Not yet implemented |
| Webcam and microphone demonstration | Experimental / in development |

## Preliminary audio results

Performance on the **MELD validation split**, using the same MFCC feature representation:

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Random Forest | 43.59% | 0.139 |
| SVM | 25.63% | 0.202 |

These are **baseline results**, not established real-world emotion-recognition accuracy. The Random Forest model frequently predicts *neutral*, reflecting a major limitation of the current approach. The held-out MELD test split is reserved for final evaluation.

Evaluation CSV files are stored in `reports/model_evaluation/` where included in the repository.

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/kishan-pj/Multimodal-Emotion-Recognition-Using-Facial-Expressions-and-Speech.git
   cd Multimodal-Emotion-Recognition-Using-Facial-Expressions-and-Speech
   ```

2. Create and activate a Python virtual environment (Windows PowerShell):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the packages needed for the audio-baseline pipeline:

   ```bash
   python -m pip install numpy pandas librosa soundfile scikit-learn joblib imageio-ffmpeg
   ```

   Additional visual and demonstration scripts use packages including OpenCV, RetinaFace, PyTorch, DeepFace, and Streamlit. Their dependency versions and reproducible installation instructions will be finalised with those components.

4. Download MELD from the [official dataset website](https://affective-meld.github.io/) and place the annotation CSVs and video splits under `data/raw/MELD/` according to the input paths used by the scripts.

5. Run preprocessing and model scripts from the repository root **after checking each script's input paths and configuration**. Data, generated features, and model weights are not provided in this repository.

## Research limitations

- MELD emotion classes are imbalanced; overall accuracy can conceal poor recognition of minority classes.
- Low-resolution, blurred, occluded, or missing faces can limit visual feature quality and availability.
- A detected face is not necessarily the annotated speaker; speaker-to-face alignment is not yet verified.
- The current demonstrations display facial and speech predictions separately. They do not establish that combining modalities improves accuracy.
- Predictions are model estimates of dataset emotion categories, **not verified statements about a person's internal feelings**.

## Dataset attribution

Poria, S., Hazarika, D., Majumder, N., Naik, G., Cambria, E., & Mihalcea, R. (2019). **MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations.** *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 527–536. https://aclanthology.org/P19-1050/

MELD media and annotations are obtained separately and are not redistributed in this repository. Follow the dataset provider's terms of use.

## Project status

**Research in progress.** Development scripts, experimental analyses, and documentation are added in stages as they are reviewed. This repository supports an academic investigation; the working prototypes are supporting artefacts rather than the primary research outcome.
