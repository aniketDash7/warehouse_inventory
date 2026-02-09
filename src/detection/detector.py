"""
YOLOv8 Warehouse Item Detector

Wrapper class for YOLOv8 object detection model.
Handles model loading, inference, and post-processing.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
from dataclasses import dataclass
import yaml

try:
    from ultralytics import YOLO
    import cv2
    import torch
except ImportError as e:
    print(f"Warning: {e}")
    print("Install dependencies: pip install ultralytics opencv-python torch")


@dataclass
class Detection:
    """Single detection result"""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    
    def to_dict(self) -> Dict:
        return {
            'bbox': self.bbox,
            'confidence': float(self.confidence),
            'class_id': int(self.class_id),
            'class_name': self.class_name
        }


class WarehouseDetector:
    """
    YOLOv8-based object detector for warehouse inventory items.
    
    Example:
        detector = WarehouseDetector(model_path='models/weights/best.pt')
        detections = detector.detect(image)
    """
    
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.3,
        iou_threshold: float = 0.45,
        device: str = 'cpu',
        config_path: Optional[str] = None
    ):
        """
        Initialize detector.
        
        Args:
            model_path: Path to YOLOv8 weights file (.pt)
            conf_threshold: Minimum confidence for detections (0-1)
            iou_threshold: IoU threshold for NMS
            device: 'cpu' or 'cuda'
            config_path: Optional path to model config YAML
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        
        # Load model configuration if provided
        self.config = {}
        if config_path:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        
        # Load YOLOv8 model
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {model_path}")
        
        print(f"Loading model from {model_path}...")
        self.model = YOLO(str(self.model_path))
        
        # Set device
        if device == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = 'cpu'
        
        # Get class names
        self.class_names = self.model.names
        print(f"Model loaded. Classes: {self.class_names}")
    
    def detect(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None,
        return_annotated: bool = False
    ) -> Tuple[List[Detection], Optional[np.ndarray]]:
        """
        Detect objects in a single image.
        
        Args:
            image: Input image (numpy array, BGR format)
            conf_threshold: Override default confidence threshold
            return_annotated: If True, return annotated image
            
        Returns:
            Tuple of (detections, annotated_image)
            If return_annotated=False, annotated_image will be None
        """
        conf = conf_threshold if conf_threshold is not None else self.conf_threshold
        
        # Run inference
        results = self.model.predict(
            source=image,
            conf=conf,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        # Parse results
        detections = []
        result = results[0]
        
        for box in result.boxes:
            detection = Detection(
                bbox=tuple(box.xyxy[0].cpu().numpy()),
                confidence=float(box.conf[0]),
                class_id=int(box.cls[0]),
                class_name=self.class_names[int(box.cls[0])]
            )
            detections.append(detection)
        
        # Generate annotated image if requested
        annotated_img = None
        if return_annotated:
            annotated_img = result.plot()  # Returns BGR image with boxes
        
        return detections, annotated_img
    
    def detect_batch(
        self,
        images: List[np.ndarray],
        conf_threshold: Optional[float] = None
    ) -> List[List[Detection]]:
        """
        Detect objects in multiple images (batch processing).
        
        Args:
            images: List of input images
            conf_threshold: Override default confidence threshold
            
        Returns:
            List of detection lists (one per image)
        """
        conf = conf_threshold if conf_threshold is not None else self.conf_threshold
        
        results = self.model.predict(
            source=images,
            conf=conf,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        all_detections = []
        for result in results:
            detections = []
            for box in result.boxes:
                detection = Detection(
                    bbox=tuple(box.xyxy[0].cpu().numpy()),
                    confidence=float(box.conf[0]),
                    class_id=int(box.cls[0]),
                    class_name=self.class_names[int(box.cls[0])]
                )
                detections.append(detection)
            all_detections.append(detections)
        
        return all_detections
    
    def count_items(self, image: np.ndarray) -> Dict[str, int]:
        """
        Count detected items by class.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary mapping class names to counts
        """
        detections, _ = self.detect(image)
        
        counts = {}
        for det in detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        
        return counts
    
    def get_model_info(self) -> Dict:
        """Get model metadata"""
        info = {
            'model_path': str(self.model_path),
            'device': self.device,
            'conf_threshold': self.conf_threshold,
            'iou_threshold': self.iou_threshold,
            'classes': self.class_names,
            'num_classes': len(self.class_names)
        }
        
        if self.config:
            info['training_metrics'] = self.config.get('training_metrics', {})
        
        return info


if __name__ == "__main__":
    # Test the detector
    print("Testing WarehouseDetector...")
    
    # Load sample image
    test_img_path = "data/processed/test_image.jpg"
    if os.path.exists(test_img_path):
        img = cv2.imread(test_img_path)
        
        detector = WarehouseDetector(
            model_path="models/weights/warehouse_yolov8n_best.pt",
            conf_threshold=0.3
        )
        
        detections, annotated = detector.detect(img, return_annotated=True)
        
        print(f"\nDetected {len(detections)} items:")
        for i, det in enumerate(detections, 1):
            print(f"  {i}. {det.class_name} (conf: {det.confidence:.2f})")
        
        # Save annotated image
        if annotated is not None:
            cv2.imwrite("test_output_annotated.jpg", annotated)
            print("\nAnnotated image saved to: test_output_annotated.jpg")
    else:
        print(f"Test image not found: {test_img_path}")
        print("Place a test image there or update the path.")
