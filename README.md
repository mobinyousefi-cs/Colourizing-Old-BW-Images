# Colourizing Old B&W Images

Colourizing Old B&W Images is a deep learning project that restores colour to historical or grayscale photographs using a pre-trained OpenCV DNN colourization model.

Given a black-and-white (grayscale) image, the model predicts the **a** and **b** chrominance channels in the CIE Lab colour space and reconstructs a full-colour image. This repository provides a clean, production-style Python implementation with a simple command-line interface and modular design.

---

## 📸 Project Overview

### Lab Colour Space

We use the **Lab** colour space instead of RGB because it separates lightness from colour:

- **L channel** – Lightness (grayscale content)
- **a channel** – Green ↔ Red
- **b channel** – Blue ↔ Yellow

In Lab, all grayscale information is contained in the **L channel**, which makes it natural to formulate the problem as:

> **Predict the a and b channels given the L channel of a grayscale image.**

We leverage a pre-trained Caffe model (trained on ImageNet) distributed by OpenCV. The neural net is trained with the L channel as input and the a,b channels as targets.

---

## ✨ Features

- Colourize **single images** from the command line
- Batch-process **entire folders** of black-and-white images
- Modular, testable Python package (`src/` layout)
- Clean configuration via a small `ModelConfig` dataclass
- Reproducible and extensible code structure

---

## 🏗 Repository Structure

```text
colourizing-old-bw-images/
├─ pyproject.toml
├─ README.md
├─ LICENSE
├─ .gitignore
├─ .editorconfig
├─ .github/
│  └─ workflows/
│     └─ ci.yml
├─ models/
│  ├─ colorization_deploy_v2.prototxt
│  ├─ colorization_release_v2.caffemodel
│  └─ pts_in_hull.npy
├─ src/
│  └─ colorize_bw_images/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ model.py
│     ├─ image_io.py
│     ├─ pipeline.py
│     └─ cli.py
└─ tests/
   └─ test_imports.py
```

> **Note:** The `models/` directory is not tracked here; you must download the Caffe model, `.prototxt`, and `pts_in_hull.npy` and place them there.

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/mobinyousefi-cs/colourizing-old-bw-images.git
cd colourizing-old-bw-images
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
# or
.venv\Scripts\activate    # Windows
```

### 3. Install dependencies

We use `pyproject.toml` with the modern build system interface.

```bash
pip install -e .
```

This installs the package in editable mode as `colorize-bw-images`.

---

## 📥 Model Files

You need three files provided by the OpenCV colourization model:

- `colorization_deploy_v2.prototxt` – network architecture
- `colorization_release_v2.caffemodel` – pre-trained weights
- `pts_in_hull.npy` – cluster centers for the ab channels

Place them under `models/`:

```text
models/
├─ colorization_deploy_v2.prototxt
├─ colorization_release_v2.caffemodel
└─ pts_in_hull.npy
```

By default, the code assumes these relative paths. You can override them via CLI options if needed.

---

## 🚀 Usage

After installation (`pip install -e .`), the package exposes a console script:

```bash
colorize-bw-images --help
```

### 1. Colourize a Single Image

```bash
colorize-bw-images \
  single \
  --input path/to/grayscale.jpg \
  --output path/to/colourized.jpg
```

Optional arguments:

- `--prototxt PATH` – path to the `.prototxt` file
- `--model PATH` – path to the `.caffemodel` file
- `--points PATH` – path to `pts_in_hull.npy`

If omitted, defaults from `ModelConfig` (pointing to `models/`) are used.

### 2. Batch Colourize All Images in a Folder

```bash
colorize-bw-images \
  folder \
  --input-dir data/bw_input/ \
  --output-dir data/color_output/ \
  --pattern "*.jpg"
```

This will:

- Scan `--input-dir` for files matching the glob `--pattern`
- Colourize each image
- Save results in `--output-dir` with the same filenames

---

## 🧠 How It Works (High Level)

1. **Load grayscale image** (BGR or single-channel).
2. **Convert to Lab** and extract the **L channel** and its original resolution.
3. **Resize L to 224×224**, normalize, and subtract 50 (as done during model training).
4. **Forward pass through the DNN** to predict the **a** and **b** channels.
5. **Resize predicted a,b** back to the original image size.
6. **Concatenate L, a, b** to form a Lab image.
7. **Convert Lab → BGR** and save the resulting colour image.

The model is fully feed-forward at inference time, so colourization is fairly fast even on CPU.

---

## 🧪 Tests

Basic tests are provided under `tests/` to ensure that:

- The package imports correctly
- The CLI entrypoint is importable
- The configuration layer behaves as expected

Run tests with:

```bash
pip install -e .[dev]
pytest
```

(See `pyproject.toml` for dev dependencies.)

---

## 🧩 Extending the Project

Some ideas for extension:

- Add a small **API server** (FastAPI / Flask) for HTTP-based colourization
- Integrate with a **web UI** (Streamlit / Gradio) for interactive demos
- Compare OpenCV’s colourization DNN with **GAN-based** colourization models
- Add support for **video colourization** frame-by-frame

The codebase is structured to make these experiments straightforward.

---

## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

---

## ✍️ Author

**Mobin Yousefi**  
GitHub: https://github.com/mobinyousefi-cs

If you use this codebase as part of your research or projects, consider starring the repository and citing it in your work.

