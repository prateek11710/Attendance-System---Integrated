
import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MASK_MODEL = BASE_DIR / "models" / "mask_detector.onnx"
FACE_MODEL = BASE_DIR / "models" / "blaze_face_short_range.tflite"

CAMERA_INDEX = 0  # 0 = laptop camera, 1 = DroidCam

# Load mask classifier
session = ort.InferenceSession(
    str(MASK_MODEL),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Load MediaPipe face detector
options = mp.tasks.vision.FaceDetectorOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(FACE_MODEL)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    min_detection_confidence=0.6
)

def classify_face(face):
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224))

    # MobileNetV2 preprocessing
    tensor = resized.astype(np.float32)
    tensor = (tensor / 127.5) - 1.0
    tensor = np.expand_dims(tensor, axis=0)

    probabilities = session.run(
        [output_name],
        {input_name: tensor}
    )[0][0]

    mask_probability = float(probabilities[0]) * 100
    no_mask_probability = float(probabilities[1]) * 100

    return mask_probability, no_mask_probability


camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)

if not camera.isOpened():
    raise RuntimeError("Could not open camera")

with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:

    while True:
        success, frame = camera.read()

        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = detector.detect(mp_image)

        if result.detections:
            for detection in result.detections:

                box = detection.bounding_box

                x1 = max(0, box.origin_x)
                y1 = max(0, box.origin_y)
                x2 = min(frame.shape[1], x1 + box.width)
                y2 = min(frame.shape[0], y1 + box.height)

                face = frame[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                mask, no_mask = classify_face(face)

                if mask > no_mask:
                    label = f"MASK: {mask:.1f}%"
                    color = (0, 220, 0)
                else:
                    label = f"NO MASK: {no_mask:.1f}%"
                    color = (0, 0, 255)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        else:
            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 220, 240),
                2
            )

        cv2.imshow("New Mask Classifier Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
