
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

        # Match original live_mask_detector.py preprocessing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(
            rgb_frame,
            (96, 96),
            interpolation=cv2.INTER_AREA
        )

        input_tensor = np.expand_dims(
            resized.astype(np.float32),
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
