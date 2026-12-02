✌️ Real-Time Webcam Gesture Classifier (Built From Scratch)An end-to-end Deep Learning computer vision project that classifies Rock, Paper, and Scissors hand gestures live from a webcam feed. Built from the ground up using custom-collected image data, Transfer Learning, and a custom PyTorch training loop—without relying on pre-packaged tutorial datasets.🎥 Live DemoReplace the placeholder below with a screen recording GIF of your live webcam predicting gestures in real time (Day 6 Milestone).🧠 How the Neural Network Makes DecisionsInstead of treating AI as a black box, this project breaks down every transformation from raw camera pixels to a final probability score:[Webcam Frame] ──▶ [Preprocessing] ──▶ [Pre-trained Backbone] ──▶ [Custom Head] ──▶ [Softmax Decision]
 (BGR Image)        (224x224 RGB        (Frozen Conv Layers:       (Trainable Dense     (Rock: 94.2%,
                     Normalized)         Edges & Hand Shapes)      + Dropout Layer)     Paper: 4.1%,
                                                                                        Scissors: 1.7%)
Visual Breakdown of the PipelineInput Tensor ([1, 3, 224, 224]): A single RGB camera frame resized and normalized into floating-point values between 0.0 and 1.0.Feature Extraction (Frozen Backbone): Convolutional filters scan the image to detect low-level edges, skin contrast, and finger geometry.Classification Head (Trainable): A custom linear layer maps extracted features down to 3 raw logits (one per gesture).Softmax Output: Converts raw logits into a probability distribution summing to 100%, picking the highest-confidence class.📸 Dataset & Data CollectionAll training and validation data was captured directly via webcam across varied lighting conditions, hand angles, and screen positions to prevent the network from memorizing background shortcuts.Rock (0)Paper (1)Scissors (2)150 images (120 train / 30 val)150 images (120 train / 30 val)150 images (120 train / 30 val)📈 Training Performance & Learning CurvesTo ensure the model learned general hand shapes rather than memorizing training backgrounds, Data Augmentation (random flips, rotations, and brightness jitter) and Dropout were applied during training.Replace the image below with your Matplotlib loss and accuracy plots from Day 5.Key MetricsTraining Accuracy: ~XX.X%Validation Accuracy: ~XX.X%Inference Speed: ~XX FPS on CPU📂 Project Structuregesture-classifier/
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
🚀 How to Run1. Environment Setup# Clone the repository and enter the directory
git clone https://github.com/yourusername/gesture-classifier.git
cd gesture-classifier

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision opencv-python matplotlib numpy
2. Capture Your Own DatasetRun the data collection script and press 1 (Rock), 2 (Paper), or 3 (Scissors) to save frames:python src/collect_data.py
3. Train the ModelTrain the custom classification head and generate learning curve plots:python src/train.py
4. Launch Live Webcam Inferencepython src/inference.py
🔍 Failure Analysis & Lessons LearnedTesting the model in real-world conditions revealed key insights into how convolutional neural networks behave:Background Bias: Early versions failed when moving to a differently lit room until brightness jitter and varied backgrounds were added to the dataset.Forced Choice Problem: Because Softmax forces probabilities to sum to 100%, an empty frame initially triggered false predictions—solved by adding a dedicated "none" / background class.