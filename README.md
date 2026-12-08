# Brain Tumor Detection from MRI Images

An educational deep-learning mini project that trains a convolutional neural network (CNN) to classify brain MRI images into `no` and `yes` tumor folders. The app is built with Streamlit and can be deployed as a Python web service on Render.

> **Medical disclaimer:** This is a student demonstration, not a medical device. It has not been clinically validated and must not be used to diagnose, rule out, or make treatment decisions about a brain tumor.

## Project files

- `train.py` trains and saves the CNN.
- `app.py` provides the image upload and prediction interface.
- `render.yaml` describes the Render web service.
- `requirements.txt` lists the Python dependencies.

## 1. Prepare the MRI dataset

The project brief did not include image files or a trained model. Place your labeled images in this directory structure:

```text
brain_mri/
├── no/
│   ├── image_001.jpg
│   └── ...
└── yes/
    ├── image_001.jpg
    └── ...
```

Use `no` for images labeled no tumor and `yes` for images labeled tumor. Keep the dataset private and make sure you have permission to use it. The dataset is excluded from Git by `.gitignore`.

## 2. Train the model

Use Python 3.11 in a virtual environment, then run:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --data-dir brain_mri --epochs 5
```

Training uses 128 × 128 RGB images, rescales pixel values to 0–1, reserves 20% of the images for validation, and writes the model to `artifacts/brain_tumor_model.keras`. The reported validation accuracy is only a dataset-level project metric; it does not establish clinical performance.

## 3. Run the app locally

```bash
streamlit run app.py
```

The app displays predictions only when `artifacts/brain_tumor_model.keras` exists. If no model is present, it shows the training command instead of producing a made-up result.

## 4. Deploy to GitHub and Render

1. Create a GitHub repository for this folder and push the project files.
2. In Render, choose **New** → **Blueprint**, connect that repository, and let Render read `render.yaml`.
3. Review the service settings and deploy. Render provides the live `onrender.com` address after the build succeeds.
4. After training, add the model file to `artifacts/` and push a new commit to trigger another deploy. Do not commit the MRI dataset.

The free Render service can sleep after inactivity. TensorFlow model inference needs enough memory for the selected Render instance; if the service exceeds its available memory, use a larger instance or a smaller deployment model.

## Dataset and model limitations

The brief did not identify a dataset, include MRI images, or provide trained weights, so this repository contains the training and inference code but no pre-trained model. Results depend on the quality, labels, balance, and representativeness of the dataset you supply. This binary classifier does not identify tumor type, location, or severity.
