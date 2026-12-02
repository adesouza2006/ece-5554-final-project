from ultralytics import YOLO
from pathlib import Path
import numpy as np
import cv2

model = YOLO("weights.pt")
project_root = Path(__file__).resolve().parents[2]
results = model.predict(
    source=str(project_root / "data" / "raw" / "airball_test.mp4"),
    show=True,
    stream=True,
)

for result in results:
    annotated_frame = result.plot()
    cv2.imshow("YOLO detections", annotated_frame)

    # Wait for a key before showing the next frame; Q exits.
    if cv2.waitKey(0) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()