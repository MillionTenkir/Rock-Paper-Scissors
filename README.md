# ✌️ Real-Time Webcam Gesture Classifier (Built From Scratch)

An end-to-end Deep Learning computer vision project that classifies **Rock, Paper, and Scissors** hand gestures live from a webcam feed. Built from the ground up using custom-collected image data, Transfer Learning, and a custom PyTorch training loop—without relying on pre-packaged tutorial datasets.

---

## 🎥 Live Demo

<!-- > *Replace the placeholder below with a screen recording GIF of your live webcam predicting gestures in real time (Day 6 Milestone).* -->

![Live Gesture Classification Demo](assets/demo_live_inference.gif)

---

## 🧠 How the Neural Network Makes Decisions

Instead of treating AI as a black box, this project breaks down every transformation from raw camera pixels to a final probability score:

```
[Webcam Frame] ──▶ [Preprocessing] ──▶ [Pre-trained Backbone] ──▶ [Custom Head] ──▶ [Softmax Decision]
 (BGR Image)        (224x224 RGB        (Frozen Conv Layers:       (Trainable Dense     (Rock: 94.2%,
                     Normalized)         Edges & Hand Shapes)      + Dropout Layer)     Paper: 4.1%,
                                                                                        Scissors: 1.7%)
```

### Visual Breakdown of the Pipeline
1. **Input Tensor (`[1, 3, 224, 224]`):** A single RGB camera frame resized and normalized into floating-point values between `0.0` and `1.0`.
2. **Feature Extraction (Frozen Backbone):** Convolutional filters scan the image to detect low-level edges, skin contrast, and finger geometry.
3. **Classification Head (Trainable):** A custom linear layer maps extracted features down to **3 raw logits** (one per gesture).
4. **Softmax Output:** Converts raw logits into a probability distribution summing to `100%`, picking the highest-confidence class.

---

## 📸 Dataset & Data Collection

All training and validation data was captured directly via webcam across varied lighting conditions, hand angles, and screen positions to prevent the network from memorizing background shortcuts.

| Rock (`0`) | Paper (`1`) | Scissors (`2`) |
| :---: | :---: | :---: |
| ![Rock Sample](assets/sample_rock.jpg) | ![Paper Sample](assets/sample_paper.jpg) | ![Scissors Sample](assets/sample_scissors.jpg) |
| *150 images (120 train / 30 val)* | *150 images (120 train / 30 val)* | *150 images (120 train / 30 val)* |

---

## 📈 Training Performance & Learning Curves

To ensure the model learned general hand shapes rather than memorizing training backgrounds, **Data Augmentation** (random flips, rotations, and brightness jitter) and **Dropout** were applied during training.

<!-- > *Replace the image below with your Matplotlib loss and accuracy plots from Day 5.* -->

![Training and Validation Learning Curves](assets/learning_curves.png)

### Key Metrics
* **Training Accuracy:** `~XX.X%`
* **Validation Accuracy:** `~XX.X%`
* **Inference Speed:** `~XX FPS` on CPU

---

## 📂 Project Structure

```text
gesture-classifier/
├── assets/                  # GIFs, sample frames, and learning curve plots for README
├── data/
│   ├── train/               # 80% of captured frames (augmented during training)
│   └── val/                 # 20% unseen frames for honest evaluation
├── models/                  # Saved best model weights (.pth)
├── src/
│   ├── collect_data.py      # Interactive webcam frame capture tool (Keys 1, 2, 3)
│   ├── dataset.py           # Tensor preprocessing, normalization & DataLoaders
│   ├── model.py             # Transfer learning architecture & custom head
│   ├── train.py             # Custom forward/backward training & validation loop
│   └── inference.py         # Real-time webcam prediction & confidence overlay
└── README.md
```

---

## 🚀 How to Run

### 1. Environment Setup
```bash
# Clone the repository and enter the directory
git clone https://github.com/MillionTenkir/Rock-Paper-Scissors.git
cd Rock-Paper-Scissors

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision opencv-python matplotlib numpy
```

### 2. Capture Your Own Dataset
Run the data collection script and press `1` (Rock), `2` (Paper), or `3` (Scissors) to save frames:
```bash
python src/collect_data.py
```

### 3. Train the Model
Train the custom classification head and generate learning curve plots:
```bash
python src/train.py
```

### 4. Launch Live Webcam Inference
```bash
python src/inference.py
```

---

## 🔍 Failure Analysis & Lessons Learned

Testing the model in real-world conditions revealed key insights into how convolutional neural networks behave:
* **Background Bias:** Early versions failed when moving to a differently lit room until brightness jitter and varied backgrounds were added to the dataset.
* **Forced Choice Problem:** Because Softmax forces probabilities to sum to `100%`, an empty frame initially triggered false predictions—solved by adding a dedicated `"none"` / background class.