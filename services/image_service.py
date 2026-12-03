import os
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

class ImageProcessor:
    def __init__(self, model_path: str = "models/corner_detector.onnx"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        # Load ONNX model
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.image_size = 224

    def normalize_image(self, image: np.ndarray, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        image = (image / 255.0).astype("float32")
        image[:, :, 0] = (image[:, :, 0] - mean[0]) / std[0]
        image[:, :, 1] = (image[:, :, 1] - mean[1]) / std[1]
        image[:, :, 2] = (image[:, :, 2] - mean[2]) / std[2]
        return image

    def resize_longest_max_size(self, image: np.ndarray, max_size=224):
        height, width = image.shape[:2]
        ratio = max_size / max(width, height)
        new_width = max(1, int(width * ratio))
        new_height = max(1, int(height * ratio))
        return cv2.resize(image, (new_width, new_height), cv2.INTER_LINEAR)

    def pad_if_needed(self, image: np.ndarray, target_size: int):
        height, width, _ = image.shape
        y0 = (target_size - height) // 2
        x0 = (target_size - width) // 2
        
        background = np.zeros((target_size, target_size, 3), dtype="uint8")
        background[y0:(y0 + height), x0:(x0 + width), :] = image
        return background

    def heatmap2keypoints(self, heatmap: np.ndarray) -> list:
        indx = heatmap.reshape(-1, self.image_size * self.image_size).argmax(axis=1)
        row = indx // self.image_size
        col = indx % self.image_size
        keypoints_array = np.stack((col, row), axis=1)
        return keypoints_array.tolist()

    def centercrop_keypoints(self, keypoints: list, crop_height: int, crop_width: int, image_height: int, image_width: int):
        y_diff = (image_height - crop_height) // 2
        x_diff = (image_width - crop_width) // 2
        return [[x - x_diff, y - y_diff] for x, y in keypoints]

    def resize_keypoints(self, keypoints: list, current_height: int, current_width: int, target_height: int, target_width: int):
        keypoints_resize = []
        for x, y in keypoints:
            x_resize = (x / current_width) * target_width
            y_resize = (y / current_height) * target_height
            keypoints_resize.append([int(x_resize), int(y_resize)])
        return keypoints_resize

    def point_dist(self, p0, p1):
        x0, y0 = p0
        x1, y1 = p1
        return ((x0 - x1)**2 + (y0 - y1)**2)**0.5

    def receipt_asp_ratio(self, keypoints: list, mode="mean"):
        h0 = self.point_dist(keypoints[0], keypoints[3])
        h1 = self.point_dist(keypoints[1], keypoints[2])
        w0 = self.point_dist(keypoints[0], keypoints[1])
        w1 = self.point_dist(keypoints[2], keypoints[3])

        if mode == "max":
            h = max(h0, h1)
            w = max(w0, w1)
        elif mode == "mean":
            h = (h0 + h1) / 2
            w = (w0 + w1) / 2
        else:
            raise ValueError("UNKNOWN MODE")
        return w / h

    def process(self, input_image: Image.Image, padding: int = 15) -> Image.Image:
        """
        Takes a raw PIL image, detects ID corners using ONNX model,
        and returns a deskewed, tightly cropped (with padding) PIL Image.
        """
        image = np.array(input_image.convert("RGB"))
        h, w, _ = image.shape

        # 1. Preprocess for the model
        image_resize = self.resize_longest_max_size(image, max_size=self.image_size)
        h_small, w_small, _ = image_resize.shape
        image_pad = self.pad_if_needed(image_resize, target_size=self.image_size)
        image_norm = self.normalize_image(image_pad)
        
        image_array = np.transpose(image_norm, (2, 0, 1))
        image_array = np.expand_dims(image_array, axis=0)

        # 2. Run inference
        output = self.session.run([self.output_name], {self.input_name: image_array})

        # 3. Process keypoints
        output_keypoints = self.heatmap2keypoints(output[0].squeeze())
        crop_keypoints = self.centercrop_keypoints(output_keypoints, h_small, w_small, self.image_size, self.image_size)
        large_keypoints = self.resize_keypoints(crop_keypoints, h_small, w_small, h, w)

        points = np.asarray(large_keypoints, dtype=np.float32)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Invalid corners.")
        if (points[:, 0] < 0).any() or (points[:, 0] >= w).any() or (points[:, 1] < 0).any() or (points[:, 1] >= h).any():
            raise ValueError("Corners outside image.")
        if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 0.01 * w * h:
            raise ValueError("Degenerate document geometry.")
        if any(self.point_dist(points[i], points[(i+1) % 4]) < 4 for i in range(4)):
            raise ValueError("Document edges too short.")
        if not 0 <= padding <= 64:
            raise ValueError("Invalid padding.")

        # 4. Warp perspective with padding
        persp_h = 1024
        persp_asp = self.receipt_asp_ratio(large_keypoints, mode="max")
        if not 0.25 <= persp_asp <= 4.0:
            raise ValueError("Document aspect ratio outside limits.")
        persp_w = int(persp_asp * persp_h)

        origin_points = np.float32([[x, y] for x, y in large_keypoints])
        
        # Add padding by shifting target points
        target_points = np.float32([
            [padding, padding], 
            [persp_w + padding - 1, padding], 
            [persp_w + padding - 1, persp_h + padding - 1], 
            [padding, persp_h + padding - 1]
        ])

        persp_matrix = cv2.getPerspectiveTransform(origin_points, target_points)
        
        # Warp with expanded size to accommodate padding
        persp_image = cv2.warpPerspective(
            image, 
            persp_matrix, 
            (persp_w + 2 * padding, persp_h + 2 * padding), 
            cv2.INTER_LINEAR
        )
        
        return Image.fromarray(persp_image)
