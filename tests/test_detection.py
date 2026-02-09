"""
Simple test script to verify detection pipeline.
Place a test image in data/processed/test_image.jpg before running.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from src.detection import WarehouseDetector
    import cv2
    import numpy as np
    
    print("✓ Imports successful")
    
    # Check for model
    model_path = "models/weights/warehouse_yolov8n_best.pt"
    if not os.path.exists(model_path):
        print(f"\n⚠ Model not found at: {model_path}")
        print("Please train the model using notebooks/train_yolov8_colab.ipynb")
        sys.exit(1)
    
    print(f"✓ Model found at: {model_path}")
    
    # Load detector
    print("\nLoading detector...")
    detector = WarehouseDetector(model_path, conf_threshold=0.3)
    print("✓ Detector loaded")
    
    # Check for test image
    test_image_path = "data/processed/test_image.jpg"
    if not os.path.exists(test_image_path):
        print(f"\n⚠ Test image not found at: {test_image_path}")
        print("Place a warehouse image there to test detection.")
        
        # Create a dummy image for testing
        print("\nCreating dummy test image...")
        dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        os.makedirs("data/processed", exist_ok=True)
        cv2.imwrite(test_image_path, dummy_img)
        print(f"✓ Created dummy image at: {test_image_path}")
    
    # Run detection
    print(f"\nRunning detection on: {test_image_path}")
    image = cv2.imread(test_image_path)
    
    detections, annotated = detector.detect(image, return_annotated=True)
    
    print(f"\n{'='*50}")
    print(f"DETECTION RESULTS")
    print(f"{'='*50}")
    print(f"Total items detected: {len(detections)}")
    
    if detections:
        print("\nDetections:")
        for i, det in enumerate(detections, 1):
            print(f"  {i}. {det.class_name} (confidence: {det.confidence:.2%})")
        
        # Save annotated image
        output_path = "test_detection_output.jpg"
        cv2.imwrite(output_path, annotated)
        print(f"\n✓ Annotated image saved to: {output_path}")
    else:
        print("\nNo items detected. This could mean:")
        print("  - The image doesn't contain warehouse items")
        print("  - Confidence threshold is too high")
        print("  - Model needs more training")
    
    print(f"\n{'='*50}")
    print("✓ Detection pipeline test complete!")
    print(f"{'='*50}\n")
    
except ImportError as e:
    print(f"\n✗ Import error: {e}")
    print("\nInstall dependencies:")
    print("  pip install -r requirements.txt")
    sys.exit(1)
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
