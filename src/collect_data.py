import os
import time
import cv2

DATA_DIR = "data"
CLASSES = ["rock", "paper", "scissors"]

SPLIT = "train"

for cls in CLASSES:
    os.makedirs(os.path.join(DATA_DIR, SPLIT, cls), exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check Camera Permission or index.")


counts = {
    cls: len(os.listdir(os.path.join(DATA_DIR, SPLIT, cls)))
    for cls in CLASSES
}

print(f"Collecting for split: '{SPLIT}'")
print("Controls: [1] Save Rock | [2] Save Paper | [3] Save Scissors | [q] Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Flip horizontally (1) so the preview acts like a natural mirror
    frame = cv2.flip(frame, 1)

    # Create a copy for drawing UI text so we save the clean, raw frame to disk
    display_frame = frame.copy()

    # Overlay current image counts on the preview window
    status_text = (
        f"Split: {SPLIT.upper()} | "
        f"Rock: {counts['rock']}  Paper: {counts['paper']}  Scissors: {counts['scissors']}"
    )
    cv2.putText(
        display_frame,
        status_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    cv2.imshow("Gesture Data Collector", display_frame)

    # Wait 1ms for a keypress; mask with 0xFF for cross-platform ASCII compatibility
    key = cv2.waitKey(1) & 0xFF

    selected_class = None
    if key == ord("1"):
        selected_class = "rock"
    elif key == ord("2"):
        selected_class = "paper"
    elif key == ord("3"):
        selected_class = "scissors"
    elif key == ord("q"):
        break

    # 4. Save the clean frame if a gesture key was pressed
    if selected_class is not None:
        # Use millisecond timestamp so filenames never overwrite each other
        filename = f"{selected_class}_{int(time.time() * 1000)}.jpg"
        filepath = os.path.join(DATA_DIR, SPLIT, selected_class, filename)
        
        cv2.imwrite(filepath, frame)
        counts[selected_class] += 1
        print(f"Saved {filepath} (Total {selected_class}: {counts[selected_class]})")

# 5. Release hardware resources cleanly
cap.release()
cv2.destroyAllWindows()