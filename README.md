# ATUNDA - Afrogenic dance moves

This dataset contains motion data sequences extracted from the [Atunda videos](https://www.atunda.live/) using the MediaPipe pose, FMPose3D, and SAMbody4D detection libraries. The dataset of Afrogenic dance moves has been systematically collected and curated for training machine learning models for dance move classification. The data collection was performed in 3 phases:

| Phase    | Videos   | Moves |
|----------|----------|----------|
| Phase 1  | 395 | 13  |
| Phase 2  | 569  | 36  |
| Phase 3  | In progress  | In progress  |
| Total    | 964      | 49       |

It currently includes 964 move sequences covering 49 distinct dance moves from African and African Diaspora performative culture.

Dataset visual inspector: https://digitalworlds.github.io/ATUNDA-3Dmodels

### Publications:

Phase 1 dataset:

Diego Carrascosa, Tristan Pank, Qudus Onikeku, Mas'ud Onikeku, Jeremy Frusco, Osubi Craig, Angelos Barmpoutis. "Atunda: A Novel Afrogenic Dance Video Database for AI-Driven Movement Classification". Frontiers In Computer Science, Multimodal Annotation for Intangible Cultural Heritage: Embodied Knowledge and Technology (under review).

Phase 2 dataset:

Tristan Pank, Diego Carrascosa, Qudus Onikeku, Jeremy Frusco, Osubi Craig, Angelos Barmpoutis (2026). "Real-Time Computer-Assisted Afrogenic Dance Move Recognition and Analysis", In ACM International Conference on Interactive Media Experiences (IMX) ’26, Athlone, Ireland
https://doi.org/10.1145/3788851.3805020

Phase 3 dataset:

In progress.

------------------------------------------------------------------------

## Dataset Structure

The data are organized into phases.

- **Phase 1** has one folder per video, with the motion sequences estimated by `mediapipe`, `fmpose3d`, and `sam4d`. The format is described in [data/phase1/README.md](data/phase1/README.md).
- **Phase 2** has one folder per method (`fmpose3d`, `mediapipe`, and `sam-body4d`), with each containing the corresponding estimated motion sequences.

The Phase 1 sequences were corrected in December 2026. The previous version is available under the tag `phase1-before-correction`.

```text
data/
├── phase1/
│   ├── videos.csv
│   ├── obloblo/
│   │   ├── 2025/
│   │   │   ├── fmpose3d/pose.json
│   │   │   ├── mediapipe/pose.json
│   │   │   └── sam4d/pose.json
│   │   └── ...
│   └── ...
├── phase2/
│   ├── fmpose3d/
│   ├── mediapipe/
│   ├── sam-body4d/
│   └── ...
└── ...
```

------------------------------------------------------------------------

## Code and experiments

To train the models and repeat the experiments of the Phase 1 paper, follow the instructions in [code/phase1/README.md](code/phase1/README.md).

------------------------------------------------------------------------

## License

The data are provided under the [Atunda license](LICENSE). 
By downloading the data you accept the terms and conditions of the license.

Please note that:
- Commercial use is strictly prohibited.
- The license expires in 1 year from the time you download the data.
- You must delete the dataset when your license expires.
- You can renew the license and re-download the dataset, as some of the data may have changed. (Why? Because performers may request to remove their data, or contribute new data). 
