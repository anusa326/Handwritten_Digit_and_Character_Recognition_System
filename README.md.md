# Handwritten Math Expression Solver

A computer vision and deep learning pipeline that automatically detects, segments, normalizes, and evaluates handwritten mathematical expressions from images. Built using OpenCV, TensorFlow/Keras, and Python's Abstract Syntax Tree (`ast`) module, it processes full-page photos—suppressing shadows, paper grain, and ruled notebook lines—to deliver annotated bounding-box visualizations and accurate arithmetic evaluation.

---

## Key Features

- **Shadow & Ruled-Line Suppression:** Uses adaptive Gaussian background subtraction, Otsu thresholding, and horizontal morphological filtering (`extract_clean_ink_mask`) to isolate pen or pencil strokes from uneven lighting and notebook lines without erasing `-` or `+` signs.
- **Noise-Resistant Character Segmentation:** Identifies individual handwritten symbols (`segment_characters`), filters out tiny paper specks and aspect/size outliers, pads bounding boxes, and groups characters into natural top-to-bottom, left-to-right reading order.
- **Distance-Transform Stroke Normalization:** Dynamically estimates stroke radius (`prepare_28x28_input`) and applies targeted morphological dilation so thin or thick handwriting is standardized onto a `28×28` white canvas with solid black ink before inference.
- **3-Variant Ensemble CNN Recognition:** Evaluates each segmented character across three scale and stroke-thickness presets (`predict_character_ensemble`) and averages softmax probabilities across 16 classes (`0–9`, `+`, `-`, `*`, `%`, `[`, `]`) for stable predictions.
- **Safe AST Math Evaluator:** Parses and computes expressions (`calculate_expression`) via a restricted `ast` node evaluator instead of `eval()`, supporting bracket grouping (`[` `]` $\rightarrow$ `(` `)`), implicit multiplication (e.g., `2(3+4)` $\rightarrow$ `2*(3+4)`), leading-zero cleanup, and optional `%`-as-division mapping.
- **Colab-Ready File Resolution & Visual Export:** Automatically locates or prompts to upload `math_solver_model.h5` and input images in Google Colab (`resolve_file`), handles Keras `.h5` compatibility fallbacks, and saves an annotated output image (`handwritten_math_solver_result.png`) alongside a `28×28` preprocessed character strip.

---

## System Architecture

```text
Input Image (Full-Page / Cropped Photo)
   │
   ▼
[Stage 1: Background Normalization & Ink Extraction]
   │  • Adaptive Gaussian Background Subtraction + Otsu Thresholding
   │  • Horizontal Ruled-Line & Speckle Removal
   ▼
[Stage 2: Contour Segmentation & Reading-Order Sorting]
   │  • Minimum Area & Size Outlier Filtering
   │  • Row Grouping (Top-to-Bottom, Left-to-Right)
   ▼
[Stage 3: 28×28 Stroke Normalization & 3-Scale Ensemble CNN]
   │  • Distance-Transform Stroke Standardization
   │  • Softmax Probability Averaging across 3 Scale/Stroke Presets
   ▼
[Stage 4: Safe AST Evaluation & Visual Reporting]
   • Bracket & Implicit Multiplication Parsing (ast)
   • Annotated Result Image + 28×28 Input Preview Strip
```

---

## Sample Output

### 1. Annotated Expression Detection & Evaluation (`321+246 = 567`)
![Annotated Expression Output](assets/handwritten_math_solver_result.png)

### 2. Preprocessed `28×28` CNN Input Strip
![CNN 28x28 Previews](assets/cnn_previews.png)

> **Note:** Place your generated `handwritten_math_solver_result.png` (and optional preview strip screenshot) inside an `assets/` folder in your repository so GitHub renders them automatically.

---

## Supported Vocabulary

The pre-trained CNN (`math_solver_model.h5`) classifies 16 distinct tokens in exact index order:

```python
['%', '*', '+', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', ']']
```

| Category | Tokens | Notes |
| :--- | :--- | :--- |
| **Digits** | `0` – `9` | Automatically strips leading zeros on multi-digit integers |
| **Operators** | `+`, `-`, `*`, `%` | Set `percent_as_division=True` to treat `%` as `/` |
| **Brackets** | `[`, `]` | Mapped to `(` and `)` with implicit multiplication support |

---

## Prerequisites

- **Python 3.9+**
- **Trained CNN Weights:** `math_solver_model.h5` (placed in the project root or `/content/math_solver_model.h5` on Google Colab)
- **Dependencies:** `numpy`, `opencv-python`, `tensorflow`, `matplotlib`

---

## Setup & Usage

### Option 1: Run Locally

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/your-username/handwritten-math-solver.git
   cd handwritten-math-solver
   pip install numpy opencv-python tensorflow matplotlib
   ```

2. **Set your input image path in `handwritten_math_solver.py`:**
   ```python
   read_and_calculate(
       "path/to/your/image.png",
       rotate_deg=0,
       percent_as_division=False,
       output_name="handwritten_math_solver_result.png",
       show_output=True,
       auto_download=False,
   )
   ```

3. **Run the solver:**
   ```bash
   python handwritten_math_solver.py
   ```

---

### Option 2: Run in Google Colab

1. Upload `math_solver_model.h5` and your handwritten math image (e.g., `image pic1.png`) to `/content/`—or run the script directly to trigger Colab's interactive upload prompt.
2. Execute `handwritten_math_solver.py` in a Colab cell.
3. The script displays the annotated result (`321+246 = 567`) and the `28×28` character strip inline, and saves `/content/handwritten_math_solver_result.png` (set `auto_download=True` to download it automatically).

---

## Repository Structure

```text
├── README.md
├── handwritten_math_solver.py          # End-to-end segmentation, CNN ensemble & AST solver
├── math_solver_model.h5                # Pre-trained 16-class CNN weights
└── assets/
    ├── handwritten_math_solver_result.png # Annotated bounding-box & result output
    └── cnn_previews.png                # 28×28 normalized character inputs
```