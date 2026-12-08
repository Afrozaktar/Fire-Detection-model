# Fire Detection DSP Project

This project compares two YOLO fire detectors: a baseline (Model A) and a DSP-augmented model (Model B). The notebook contains the dataset preparation, training, image evaluation, and video-analysis workflow. `testing.py` runs both trained models side by side on a webcam.


## Dataset link
https://universe.roboflow.com/-jwzpw/continuous_fire/dataset/6

## Repository contents

- `Fire_Detection_DSP_Project (1).ipynb` - main project notebook.
- `testing.py` - interactive webcam comparison script.

The dataset, sample videos, and trained model checkpoint files are not included in this repository. The webcam script expects `model_A_baseline_best.pt` and `model_B_dsp_best.pt` in the same folder as `testing.py`.

## Run the notebook

The notebook is designed for Google Colab. Open it from the [GitHub repository](https://github.com/Afrozaktar/Fire-Detection-model), then select **Open in Colab** (or download the notebook and upload it to Colab).

1. Select a GPU runtime in **Runtime > Change runtime type** for practical training speed.
2. Run the notebook cells in order. The setup cell installs the required packages.
3. For the real dataset workflow, provide a Roboflow API key when prompted. The notebook uses the Continuous Fire dataset, version 6. Do not add your API key to the notebook or commit it to GitHub.
4. Follow the notebook prompts to upload video clips and label whether each clip contains fire, including fire onset time for fire clips.
5. Review the generated reports and results in the notebook.

To run the synthetic smoke test instead of the real dataset workflow, set `SMOKE_TEST = True` in the notebook settings cell before running the cells. This checks the pipeline with synthetic data; it is not a substitute for evaluating on real data.

## Run the webcam comparison

Use Python on a computer with a webcam. Install the dependencies:

```bash
python -m pip install ultralytics opencv-python numpy
```

Put both trained checkpoint files beside `testing.py`, then run:

```bash
python testing.py
```

While the webcam window is open:

- Press `F` to label the current view as fire.
- Press `N` to label the current view as no fire.
- Press `[` or `]` to lower or raise the confidence threshold.
- Press `S` to print the current scores.
- Press `Q` or `Esc` to quit and print the final scores.

The webcam scores are based on the labels entered by the operator while the program is running; they are not a replacement for a separately labeled test-set evaluation.
