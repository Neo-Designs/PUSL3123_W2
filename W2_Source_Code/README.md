# PUSL3123 W2: Facial Expression Recognition (FER2013)

Data pipeline, baseline CNN and ablation study for Tasks 1 and 2.

## Contents

| Path | Purpose |
| --- | --- |
| `1_Data_and_Baseline.ipynb` | Data audit, split, preprocessing, baseline CNN, baseline test |
| `2_Ablation_A.ipynb` | S1 to S6: regularisation and data |
| `3_Ablation_B.ipynb` | S7 to S11: optimisation and architecture |
| `4_Final_Model.ipynb` | Comparison of all strategies, step-by-step final model |
| `5_Final_Analysis.ipynb` | Final test, calibration, Grad-CAM, robustness, PCA, comparison with people |
| `src/app.py` | Webcam application |
| `src/live_test.py` | Guided live test and its summary |
| `src/data.py`, `models.py`, `train.py`, `evaluate.py`, `metrics.py` | Data, networks, training, testing |
| `src/compose.py`, `analysis.py`, `explain.py`, `plots.py`, `recogniser.py`, `screen_light.py` | Final model, analyses, Grad-CAM, figures, application parts |
| `configs/` | One file per experiment, listing only what differs from the baseline |

## Webcam application

Python 3.10 or later is needed, but no GPU. The application reads the trained network from `outputs/final_model.pt`.

```
pip install -r requirements.txt
python src/app.py
```

| Key | Action |
| --- | --- |
| `q` | Quit |
| `g` | Grad-CAM overlay |
| `b` | Probability bars |
| `m` | Mirror the picture |
| `l` | Screen light: white full screen around the video |

| Option | Meaning |
| --- | --- |
| `--source 1` | Another camera, or the path of a video or image |
| `--record demo.mp4` | Save the annotated video |
| `--auto-light` | Turn the screen light on by itself when the face is dark |
| `--smoothing 7` | Number of frames averaged per face (1 = off) |
| `--threshold 0.5` | Confidence below which a face is marked "unsure" |
| `--margin 0.1` | Extra border around each face |
| `--detector yunet` | Neural face detector instead of the Haar cascade |
| `--model PATH` | Another model file |

When the face stays dark for a second, the application suggests the screen light. It also raises the display to full brightness, and restores it afterwards, if the optional package is installed: `pip install screen-brightness-control`.

The YuNet detector is optional. Download `face_detection_yunet_2023mar.onnx` from the OpenCV Zoo (github.com/opencv/opencv_zoo, folder `models/face_detection_yunet`) into this folder.

Frames are processed in memory. They are not stored unless `--record` is used, and they are never sent anywhere. The application labels visible expressions, not feelings.

## Running the notebooks on Google Colab

1. In Google Drive, create a folder named `PUSL3123_W2` directly under **My Drive**. Put `W2_Source_Code.zip`, `train.zip` and `test.zip` in it.
2. Open a notebook in Colab and choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all** and allow access to Google Drive when asked.
4. Afterwards, save the executed notebook with **File > Download > Download .ipynb**.

Start with Notebook 1. Once its section 1.2 has run, Notebooks 2 and 3 can run at the same time as it. Notebook 4 needs the results of all three, and Notebook 5 needs Notebook 4. All results go to `PUSL3123_W2/outputs`. A finished run is reloaded and not repeated, so after a disconnection it is enough to choose **Run all** again.

## Running the experiments on a local machine

Place `train.zip` and `test.zip` in this folder. The notebooks run from here in the order 1 to 5. Single experiments can also be started from the command line:

```
python src/train.py --config configs/baseline.json
python src/evaluate.py --run baseline
```

## Live test

```
python src/live_test.py --person 1 --pilot
python src/live_test.py --pilot-summary
python src/live_test.py --person 1 --condition normal
python src/live_test.py --summary
```

The pilot chooses the border around the face, and its trials are not counted in the results. Conditions: `normal`, `dim`, `dim_screen_light` (the same dim room with the screen light on), `side_light`, `glasses`, `head_turned`, `far`. Only predictions are stored, never pictures.

## Reproducibility

The validation split is fixed, and all random number generators are seeded (42, 43 and 44). `outputs/environment.txt` lists the package versions used for the reported results. Small differences remain possible between GPU models and PyTorch versions.

## Acknowledgements

FER2013: Goodfellow et al. (2013). Haar cascade and YuNet: OpenCV.
