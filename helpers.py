import cv2
import numpy as np

def read_image(file) -> np.ndarray:
    """Convert uploaded file to OpenCV image."""
    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
