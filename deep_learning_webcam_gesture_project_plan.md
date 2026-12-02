# Project Roadmap: Live Webcam Gesture Recognizer (From Scratch)

**Goal:** Build, train, debug, and deploy a real-time deep learning image classifier using your own webcam data—without relying on pre-packaged tutorial datasets.  
**Daily Commitment:** 2 Hours / Day  
**Estimated Timeline:** 7 Days (14 Hours Total)  
**Rule of Engagement:** No copy-pasting complete scripts. You will build each module piece by piece, inspect the math/shapes at every stage, and verify each milestone before moving on.

---

## Tech Stack Setup (Keep It Minimal)
* **Language:** Python 3.10+
* **Deep Learning Framework:** PyTorch (`torch`, `torchvision`) **or** TensorFlow/Keras
* **Computer Vision / Webcam:** OpenCV (`opencv-python`)
* **Visualization & Math:** Matplotlib, NumPy

---

## Day 1: Environment Setup & Data Collection Pipeline (2 Hours)
**Core Concept:** *Data Quality & Class Balance ("Garbage In, Garbage Out")*

### Hour 1: Workspace & Webcam Stream
* Set up a clean virtual environment (`venv` or `conda`) and install your core libraries.
* Create a project directory structure:
  ```text
  gesture_project/
  ├── data/
  │   ├── train/
  │   │   ├── rock/
  │   │   ├── paper/
  │   │   └── scissors/
  │   └── val/
  │       ├── rock/
  │       ├── paper/
  │       └── scissors/
  ├── src/
  └── models/
  ```
* Write a basic OpenCV script that opens your webcam, displays the live video feed in a window, and exits cleanly when you press `q`.

### Hour 2: Interactive Dataset Capture
* Extend your webcam script so pressing keys `1`, `2`, or `3` saves the current frame to `rock/`, `paper/`, or `scissors/`.
* **Data Collection Strategy:**
  * Capture **150 images per class** (450 total).
  * Move your hand around the frame (top-left, center, bottom-right).
  * Vary distances from the camera and tilt angles.
  * Move **30 images per class** (20%) into the `val/` folders so your validation set stays strictly separate from training.
* **Milestone 1 Check:** You have 360 training images and 90 validation images balanced across all 3 folders, with visual variety.

---

## Day 2: Preprocessing & Tensor Anatomy (2 Hours)
**Core Concept:** *Turning Physical Images into Normalized Mathematical Tensors*

### Hour 1: Building the Data Pipeline
* Write a data-loading script using your framework's folder loader (`ImageFolder` in PyTorch or `image_dataset_from_directory` in Keras).
* Apply preprocessing transformations:
  1. **Resize** every image to `224 x 224` pixels.
  2. **Convert** image format into multi-dimensional arrays (Tensors).
  3. **Normalize** pixel values from `0–255` to `0.0–1.0` (or standard ImageNet mean/std).
* Group the dataset into **mini-batches** of size `16` or `32`, with shuffling enabled for training.

### Hour 2: Inspecting the Tensors
* Pull **one single batch** from your data loader and print:
  * The shape of the image batch (e.g., `[16, 3, 224, 224]` -> Batch, Channels, Height, Width).
  * The minimum and maximum pixel values inside the tensor.
  * The shape and data type of the labels tensor (e.g., `[0, 2, 1, ...]`).
* Plot 4 images from that batch using `matplotlib` alongside their text labels to confirm your labels haven't been scrambled.
* **Milestone 2 Check:** You can inspect any batch of images as raw numbers and visually verify that tensor dimensions and labels match.

---

## Day 3: Model Architecture & Transfer Learning (2 Hours)
**Core Concept:** *Feature Extractors vs. Classification Heads*

### Hour 1: Understanding the Backbone
* Load a lightweight pre-trained convolutional network (e.g., `MobileNetV2` or `ResNet18`) with its pre-trained weights.
* Print the model summary/architecture to inspect its layers from input to output.
* **Freeze** the weights of the convolutional base (`requires_grad = False` in PyTorch / `trainable = False` in Keras) so you preserve its ability to detect edges, textures, and shapes.

### Hour 2: Customizing the Decision Layer
* Replace the original 1,000-class output layer with your own small classification head:
  * A pooling/flattening step.
  * Optional hidden dense layer with **ReLU** activation + **Dropout** (`0.2` to `0.5`).
  * Final output layer with **3 neurons** (matching your 3 gestures).
* Pass your dummy/sample batch from Day 2 through this untrained model (a single **Forward Pass**) and print the raw output scores (logits) and Softmax probabilities.
* **Milestone 3 Check:** Your model accepts a `[16, 3, 224, 224]` batch and outputs a `[16, 3]` probability matrix without shape errors.

---

## Day 4: The Training Loop from Scratch (2 Hours)
**Core Concept:** *Forward Pass, Cross-Entropy Loss, Backpropagation, and Gradient Descent*

### Hour 1: Loss & Optimizer Setup
* Define your **Loss Function**: Cross-Entropy Loss (measures the distance between predicted probabilities and the true label).
* Define your **Optimizer**: Adam or SGD with a small learning rate (e.g., `0.001` or `1e-4`), passing *only* the trainable parameters of your new classification head.

### Hour 2: Writing the Epoch Loop
* Write the training loop for **10 epochs**. Inside each epoch, explicitly implement the 5 core steps for every batch:
  1. Clear old gradients (`zero_grad()`).
  2. Run the forward pass to get predictions.
  3. Compute the loss between predictions and true labels.
  4. Run backpropagation (`loss.backward()`) to compute gradients.
  5. Step the optimizer (`optimizer.step()`) to update weights.
* Add a validation pass (with gradient tracking turned off) at the end of each epoch to measure accuracy on unseen data.
* **Milestone 4 Check:** Your training loss steadily decreases across epochs, and validation accuracy rises well above random guessing (33.3%).

---

## Day 5: Diagnosing & Fixing Overfitting (2 Hours)
**Core Concept:** *Generalization, Learning Curves, and Data Augmentation*

### Hour 1: Visualizing Learning Curves
* Record `train_loss`, `val_loss`, `train_acc`, and `val_acc` at every epoch and plot them on two side-by-side graphs using `matplotlib`.
* **Diagnose your model:**
  * Is `train_acc` ~99% while `val_acc` is stuck at ~75%? -> **Overfitting** (memorizing backgrounds/lighting).
  * Are both accuracies low (~50%)? -> **Underfitting** (learning rate too low, or too few epochs).

### Hour 2: Applying Regularization
* Add **Data Augmentation** to your training pipeline only (never validation):
  * Random horizontal flips, slight rotations ($\pm 15^\circ$), and subtle brightness/contrast jitter.
* Re-train for 12–15 epochs, save the best model weights to `models/best_gesture_model.pth` (or `.keras`), and compare your new learning curves against Hour 1.
* **Milestone 5 Check:** The gap between training accuracy and validation accuracy narrows, and your best weights are saved to disk.

---

## Day 6: Real-Time Webcam Inference (2 Hours)
**Core Concept:** *Consistency Between Training and Production Inference*

### Hour 1: Building the Inference Pipeline
* Create a standalone inference script that loads your saved model weights and switches the model to **evaluation mode** (`model.eval()` — critical for disabling Dropout and locking BatchNorm layers).
* Write a helper function that takes a single raw OpenCV webcam frame (BGR format) and converts it through the **exact same steps** used in Day 2:
  * BGR $\rightarrow$ RGB color conversion.
  * Resize to `224 x 224`.
  * Normalize pixel values.
  * Add a batch dimension (`[3, 224, 224]` $\rightarrow$ `[1, 3, 224, 224]`).

### Hour 2: Live Prediction Overlay
* Integrate the helper function into your Day 1 OpenCV webcam loop.
* Apply **Softmax** to the model's output logits to get percentages.
* Use `cv2.putText()` to draw the top predicted gesture and its confidence score (e.g., `Paper: 94.2%`) directly onto the live video window.
* **Milestone 6 Check:** You can hold up gestures in front of your webcam and watch the neural network classify them live in real time.

---

## Day 7: Stress-Testing & Failure Analysis (2 Hours)
**Core Concept:** *Understanding Neural Network Blind Spots*

### Hour 1: Breaking Your Own Model
Test your live classifier against 4 edge cases and log when confidence drops or predictions flip:
1. **New Environment:** Move to a room with different wall colors or lighting.
2. **Opposite Hand:** Use your left hand if you trained mostly on your right.
3. **Empty Frame:** Step out of the frame completely (notice how Softmax *forces* the model to pick Rock, Paper, or Scissors even when no hand is present!).
4. **Partial Occlusion:** Hold your hand halfway off-screen.

### Hour 2: Iterative Improvement (Data-Centric AI)
* Pick the #1 failure mode you discovered in Hour 1 (e.g., adding a 4th class called `"none"` / empty background so the model knows when no gesture is shown).
* Capture 100 images for that edge case, retrain for 10 epochs, and verify the fix on your live webcam.
* **Final Milestone Check:** You have built, diagnosed, and iteratively improved an end-to-end deep learning vision system from scratch.