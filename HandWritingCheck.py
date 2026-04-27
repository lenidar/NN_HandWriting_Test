"""
================================================
  Handwriting Recognition — Console App
================================================

WHAT THIS DOES:
  - Loads the trained HandwritingDetector.keras model
  - Asks you for an image path
  - Preprocesses the image the same way the model was trained
  - Outputs the predicted text and confidence per character

REQUIREMENTS:
  pip install tensorflow keras opencv-python numpy

HOW TO RUN:
  python3 handwriting_app.py

NOTE:
  Make sure HandwritingDetector.keras is in the same folder as this script.
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.backend import ctc_decode
from keras.models import load_model


# ── Alphabet — must match exactly what the model was trained on ────────────────
alphabets = u"ABCDEFGHIJKLMNOPQRSTUVWXYZ-' "
num_of_timestamps = 64


# ── Helper Functions ───────────────────────────────────────────────────────────

def preprocess(img):
    """
    Preprocesses the image exactly the same way as during training:
    - Crop or pad to 64x256
    - Rotate 90 degrees clockwise
    - Normalize pixel values to 0-1
    - Reshape to model input shape (1, 256, 64, 1)
    """
    (h, w) = img.shape

    # Create a blank white canvas of the target size
    final_img = np.ones([64, 256]) * 255

    # Crop if too large
    if w > 256:
        img = img[:, :256]
    if h > 64:
        img = img[:64, :]

    # Paste the image onto the canvas (top-left aligned)
    final_img[:h, :w] = img

    # Rotate 90 degrees clockwise — same as training
    final_img = cv2.rotate(final_img, cv2.ROTATE_90_CLOCKWISE)

    # Normalize to 0-1
    final_img = final_img / 255.

    # Reshape to (1, 256, 64, 1) — batch size of 1
    return final_img.reshape(1, 256, 64, 1)


def num_to_label(num):
    """
    Converts the model's numeric output back into readable text.
    -1 means CTC blank, which signals the end of the prediction.
    """
    ret = ""
    for ch in num:
        if ch == -1:  # CTC Blank — end of prediction
            break
        else:
            ret += alphabets[ch]
    return ret


def get_confidence_per_character(preds, decoded):
    """
    Extracts the softmax confidence score for each predicted character.
    For each character position, we take the probability of the predicted character.
    """
    confidences = []
    for char_idx in decoded[0]:
        if char_idx == -1:  # CTC Blank — stop
            break
        # Get the max probability across all time steps for this character
        char_prob = np.max(preds[0, :, char_idx])
        confidences.append((alphabets[char_idx], float(char_prob)))
    return confidences


def predict(model, image_path):
    """
    Full prediction pipeline:
    1. Load and preprocess the image
    2. Run through the model
    3. Decode CTC output
    4. Return predicted text and per-character confidence
    """
    # Load image in grayscale
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Could not load image at: {image_path}")
        print("    Please check the path and try again.\n")
        return

    # Preprocess
    processed = preprocess(image)

    # Run through model
    preds = model.predict(processed, verbose=0)

    # Decode CTC output
    decoded = ctc_decode(
        preds,
        input_length=np.ones(preds.shape[0]) * preds.shape[1],
        greedy=True
    )[0][0].numpy()

    # Convert to text
    predicted_text = num_to_label(decoded[0])

    # Get per-character confidence
    confidences = get_confidence_per_character(preds, decoded)

    return predicted_text, confidences


def print_results(predicted_text, confidences):
    """
    Prints the prediction results in a clean, readable format.
    """
    print("\n" + "=" * 52)
    print(f"Predicted Text : {predicted_text}")
    print("=" * 52)
    print("  Per-Character Confidence:")
    print("  " + "-" * 30)
    for char, confidence in confidences:
        bar = "█" * int(confidence * 20)  # simple visual bar
        print(f"  '{char}'  →  {confidence*100:5.1f}%  {bar}")
    print("=" * 52 + "\n")


# ── Main App ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 52)
    print("Handwriting Recognition — Console App")
    print("=" * 52)

    # ── Load Model ─────────────────────────────────────────────────────────────
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "HandwritingDetector.keras")

    if not os.path.exists(model_path):
        print(f"\nModel not found at: {model_path}")
        print("Make sure HandwritingDetector.keras is in the same folder as this script.\n")
        return

    print(f"\nLoading model from: {model_path}")
    model = load_model(model_path, compile=False)
    print("Model loaded!\n")

    # ── Main Loop ──────────────────────────────────────────────────────────────
    print("  Enter the path to a handwriting image to get a prediction.")

    try:
        image_path = input("Image path: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\nExiting. Goodbye!")


    # Skip empty input
    if not image_path:
        print("Please enter an image path.\n")

    # Remove surrounding quotes if user copied a path with them
    image_path = image_path.strip('"').strip("'")

    # Check if file exists
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}\n")

    # Run prediction
    print("\nRunning prediction...")
    result = predict(model, image_path)

    if result:
        predicted_text, confidences = result
        print_results(predicted_text, confidences)


if __name__ == "__main__":
    main()