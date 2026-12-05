# ISL Translator

Real-Time Indian Sign Language Detection, Word Formation & Speech Assistant.

This project is a modular Python application for live webcam sign recognition. It uses OpenCV for capture and UI overlays, MediaPipe Hands for hand detection and bounding-box extraction, a pretrained Keras/TensorFlow CNN for recognition, temporal smoothing for stable outputs, word and sentence formation, spelling correction, and offline text-to-speech.

## Setup

```powershell
pip install -r requirements.txt
```

## Model Files

The repository includes the trained model and training notebook in `models/`:

- `models/isl_model.h5`
- `models/labels.json`
- `models/ISL_Translator.ipynb`

Optional:

- `models/model_info.json`

For the current pretrained CNN, the expected input is grayscale `128x128x1` and the output is `35` classes with softmax.

The shipped label order is:

- `1` to `9`
- `A` to `Z`

If your model artifact contains a `Lambda` layer, the loader will attempt unsafe deserialization because this is a trusted local offline model.

`labels.json` may be either:

```json
["1", "2", "3"]
```

or:

```json
{"0": "1", "1": "2", "2": "3"}
```

`model_info.json` is only needed if you want to record metadata for future variants. The current application preprocesses each detected hand ROI by:

- cropping the padded hand ROI
- masking out room background outside the dilated convex hull of MediaPipe hand landmarks (`MASK_HAND_BACKGROUND = True`)
- converting to grayscale
- resizing to `128x128`
- normalizing to `[0, 1]`
- expanding to `(1, 128, 128, 1)`

## Run

```powershell
python main.py
```

Optional CLI overrides:

```powershell
python main.py --camera 0 --threshold 0.80 --hold-time 1.0
python main.py --no-mask --no-tts
```

Controls:

- `Q` quit
- `S` speak current sentence or word
- `Enter` commit the current word with spell correction
- `Space` commit word or add a space
- `Backspace` delete the last character or previous word
- `C` clear all text

## Tests & Evaluation

Run the unit test suite:

```powershell
pytest -v
```

For held-out evaluation scripts and benchmark methodology, see [evaluation/README.md](evaluation/README.md) and [PROJECT_REPORT.md](PROJECT_REPORT.md).
