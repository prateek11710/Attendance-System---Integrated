
import cv2
import numpy as np
import onnxruntime as ort

from config import MODEL_PATH, CONFIDENCE_THRESHOLD


class MaskDetector:
    def __init__(self):
        self.session = ort.InferenceSession(MODEL_PATH)

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.labels = ["unknown", "with_mask", "without_mask"]

        print("Mask detection model loaded successfully!")

    def detect(self, frame):
        h, w, _ = frame.shape

        # Match the original v4 centred-square crop
        side = min(h, w)
        sx = (w - side) // 2
        sy = (h - side) // 2

        crop = frame[sy:sy + side, sx:sx + side]

        # Match original v4 preprocessing
        rgb_96 = cv2.resize(
            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            (96, 96),
            interpolation=cv2.INTER_AREA
        )

        input_tensor = np.expand_dims(
            rgb_96.astype(np.float32) / 255.0,
            axis=0
        )

        scores = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )[0][0]

        exp_scores = np.exp(scores - np.max(scores))
        probabilities = exp_scores / np.sum(exp_scores)

        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index] * 100)

        label = self.labels[best_index]

        if confidence < CONFIDENCE_THRESHOLD:
            label = "unknown"

        return label, confidence
