# ✌️ Real-Time Webcam Gesture Classifier (Built From Scratch)

An end-to-end Deep Learning computer vision project that classifies **Paper, Rock, and Scissors** hand gestures live from a webcam feed. Built from the ground up using custom-collected image data, **MobileNetV2** Transfer Learning, and a custom PyTorch training loop—without relying on pre-packaged tutorial datasets.

---

## 🎥 Live Demo

👉 **Try it live in your browser (ONNX Runtime Web):** [rock-paper-scissors-vert-phi-85.vercel.app](https://rock-paper-scissors-vert-phi-85.vercel.app/)

![Live Gesture Classification Demo](assets/demo_live_inference.gif)

---

## 🧠 How the Neural Network Makes Decisions

Instead of treating AI as a black box, this project breaks down every transformation from raw camera pixels to a final probability score:

```text
[Webcam Frame] ──▶ [Preprocessing] ──▶ [MobileNetV2 Backbone] ──▶ [Custom Classifier] ──▶ [Softmax Decision]
 (BGR Image)       (CenterCrop 400     (Frozen Early Layers +     (1280 ──▶ 128 ──▶ 3       (Paper: 91.4%,
                    224x224 RGB         Unfrozen Top 3 Blocks)     Linear + ReLU/Dropout)    Rock: 6.2%,
                    ImageNet Norm)                                                           Scissors: 2.4%)
```

### Visual Breakdown of the Pipeline
1. **Input Tensor (`[1, 3, 224, 224]`):** A single webcam frame is center-cropped to `400×400` to focus on the hand, resized to `224×224`, converted from BGR to RGB, and standardized using ImageNet mean and standard deviation (`~[-2.12, 2.64]`).
2. **Feature Extraction (Fine-Tuned MobileNetV2):** Early convolutional filters remain frozen to preserve foundational edge detectors, while the top 3 feature blocks (`model.features[-3:]`) are unfrozen to adapt to finger geometry.
3. **Classification Head (Trainable):** A custom `nn.Sequential` head (`Dropout(0.3) -> Linear(1280, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 3)`) maps extracted visual features to **3 raw logits** (`paper: 0`, `rock: 1`, `scissors: 2`).
4. **Softmax Output:** Converts raw logits into a probability distribution summing to `100%`, displaying the top prediction and real-time FPS on screen.

---

## 📸 Dataset & Data Collection

All training (`360` images) and validation (`93` images) data was captured directly via webcam using `src/collect_data.py` across varied hand angles and positions.

| Paper (`0`) | Rock (`1`) | Scissors (`2`) |
| :---: | :---: | :---: |
| ![Paper Sample](assets/paper.jpg) | ![Rock Sample](assets/rock.jpg) | ![Scissors Sample](assets/scissors.jpg) |
| *153 images (120 train / 33 val)* | *150 images (120 train / 30 val)* | *150 images (120 train / 30 val)* |

---

## 📈 Training Performance & Iterative Improvements

Training on raw full-frame webcam images initially yielded **59.1% validation accuracy** because extended fingers (`scissors`) occupied too few pixels in the `224×224` input and the fully frozen backbone struggled to separate two-finger shapes.

Applying two targeted fixes—**`CenterCrop(400)`** to zoom in on the hand and **unfreezing `model.features[-3:]`** at a lower learning rate (`0.0003`)—boosted `scissors` recall 4× and pushed overall validation accuracy to **73.1%**.

![Training and Validation Learning Curves](assets/learning_curves.png)

### Key Metrics
* **Training Accuracy:** `99.2%` (Peak `99.7%`)
* **Best Validation Accuracy:** `73.1%` (up from `59.1%` baseline)
* **Architecture:** MobileNetV2 (`2,388,227` total params | `~1.37M` fine-tuned params)
* **Hyperparameters:** `12` Epochs, Batch Size `16`, Adam Optimizer (`lr=0.0003`), Cross-Entropy Loss

### Validation Confusion Matrix (`93` Unseen Images)

| Actual \ Predicted | Paper | Rock | Scissors |
| :--- | :---: | :---: | :---: |
| **Paper** | **19** | 4 | 10 |
| **Rock** | 1 | **29** | 0 |
| **Scissors** | 3 | 7 | **20** |

---

## 📂 Project Structure

```text
Rock-Paper-Scissors/
├── assets/                  # Sample frames, demo GIF, and learning_curves.png
├── data/
│   ├── train/               # 360 captured frames (120/class, augmented during training)
│   └── val/                 # 93 unseen frames (30–33/class) for honest evaluation
├── models/
│   ├── gesture_mobilenetv2.pth   # Saved best model weights
│   └── training_history.json     # Per-epoch train/val loss and accuracy logs
├── src/
│   ├── collect_data.py      # Interactive webcam frame capture tool (Keys 1, 2, 3)
│   ├── dataset.py           # CenterCrop, augmentation, ImageNet normalization & DataLoaders
│   ├── model.py             # MobileNetV2 transfer learning & custom classifier head
│   ├── train.py             # Custom forward/backward training & validation loop
│   ├── evaluate.py          # Generates learning curves plot & validation confusion matrix
│   └── predict_live.py      # Real-time webcam inference with crop guide box & confidence UI
└── README.md
```

---

## 🚀 How to Run

### 1. Environment Setup
```bash
# Clone the repository and enter the directory
git clone https://github.com/MillionTenkir/Rock-Paper-Scissors.git
cd Rock-Paper-Scissors

# Create and activate virtual environment (or Conda environment)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision opencv-python matplotlib pillow numpy
```

### 2. Capture Your Own Dataset
Run the data collection script and press `1` (Rock), `2` (Paper), or `3` (Scissors) to save frames:
```bash
python src/collect_data.py
```

### 3. Train & Evaluate the Model
Train the network and generate `assets/learning_curves.png` plus the validation confusion matrix:
```bash
python src/train.py
python src/evaluate.py
```

### 4. Launch Live Webcam Inference
Hold your hand inside the center `400×400` guide box and press `q` to quit:
```bash
python src/predict_live.py
```

---

## 🔍 Failure Analysis & Engineering Lessons Learned

* **Resolution & Field-of-View Bottleneck:** Resizing an entire `640×480` webcam frame directly to `224×224` compressed finger details and allowed room background clutter to dominate features. Adding `CenterCrop(400)` doubled effective hand resolution and significantly improved gesture separation.
* **Frozen Backbone vs. Partial Fine-Tuning:** Keeping 100% of MobileNetV2 frozen caused `scissors` recall to stall at `16.7%` (`5/30`). Unfreezing the last 3 convolutional blocks (`model.features[-3:]`) with a reduced learning rate (`0.0003`) allowed high-level filters to specialize on finger contours, raising `scissors` recall to `66.7%` (`20/30`).
* **Session Domain Shift:** Collecting `train` and `val` splits in separate recording sessions introduced slight lighting and distance shifts, explaining the gap between `99.2%` training accuracy and `73.1%` validation accuracy. Mixing frames across sessions and adding a `"none"` background class are clear next steps for further robustness.