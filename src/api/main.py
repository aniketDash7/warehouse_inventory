"""
FastAPI Backend for Warehouse Inventory Vision System

REST API endpoints for image processing, inventory management, and alerts.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
import cv2
import numpy as np
from datetime import datetime
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.detection import WarehouseDetector
from src.core import InventoryEngine, DatabaseManager

app = FastAPI(
    title="Warehouse Inventory Vision API",
    description="AI-powered warehouse inventory management system",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
MODEL_PATH = os.getenv('MODEL_PATH', 'models/weights/warehouse_yolov8n_best.pt')
detector = None
db_manager = DatabaseManager()


# Pydantic models
class DetectionResponse(BaseModel):
    detections: List[Dict]
    count: int
    timestamp: str


class InventoryUpdateRequest(BaseModel):
    expected_inventory: Dict[str, int]
    location: str = "Warehouse"


class InventoryCompareRequest(BaseModel):
    expected_inventory: Dict[str, int]
    location: str = "Warehouse"


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    global detector
    if os.path.exists(MODEL_PATH):
        try:
            detector = WarehouseDetector(
                model_path=MODEL_PATH,
                conf_threshold=float(os.getenv('CONFIDENCE_THRESHOLD', 0.3))
            )
            print(f"✓ Model loaded from {MODEL_PATH}")
        except Exception as e:
            print(f"⚠ Warning: Could not load model: {e}")
            print("  API will run without detection capabilities")
    else:
        print(f"⚠ Warning: Model not found at {MODEL_PATH}")
        print("  Train model using notebooks/train_yolov8_colab.ipynb")


@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "name": "Warehouse Inventory Vision API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": detector is not None,
        "endpoints": {
            "detect": "/api/detect",
            "inventory": "/api/inventory/*",
            "alerts": "/api/alerts"
        }
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": detector is not None,
        "database_connected": True
    }


@app.post("/api/detect", response_model=DetectionResponse)
async def detect_items(file: UploadFile = File(...)):
    """
    Detect items in uploaded warehouse image.
    
    Returns: List of detections with bounding boxes and confidence scores
    """
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train and load model weights."
        )
    
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Run detection
        detections, _ = detector.detect(image)
        
        # Store detection events in database
        for det in detections:
            db_manager.add_detection_event(
                sku=det.class_name,
                confidence=det.confidence,
                bbox=list(det.bbox)
            )
        
        # Format response
        detection_dicts = [det.to_dict() for det in detections]
        
        return DetectionResponse(
            detections=detection_dicts,
            count=len(detections),
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/inventory/compare")
async def compare_inventory(
    request: InventoryCompareRequest,
    file: UploadFile = File(...)
):
    """
    Compare detected inventory against expected inventory.
    
    Upload image + expected inventory → get discrepancy report
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read and detect
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        detections, _ = detector.detect(image)
        
        # Compare with expected
        engine = InventoryEngine(
            expected_inventory=request.expected_inventory,
            location=request.location
        )
        report = engine.compare(detections)
        
        # Store snapshot
        for item in report.items:
            db_manager.add_inventory_snapshot(
                sku=item.sku,
                location=item.location,
                quantity=item.actual_quantity
            )
        
        # Generate alerts for discrepancies
        for item in report.missing_items:
            db_manager.add_alert(
                alert_type='missing_items',
                message=f"Missing {abs(item.discrepancy)} {item.sku} in {item.location}",
                sku=item.sku,
                location=item.location,
                severity='high' if abs(item.discrepancy) > 5 else 'medium'
            )
        
        return JSONResponse(content=report.to_dict())
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/inventory/status")
async def get_inventory_status(
    sku: Optional[str] = Query(None),
    location: Optional[str] = Query(None)
):
    """
    Get current inventory status from database.
    """
    history = db_manager.get_inventory_history(sku=sku, location=location, limit=10)
    return {
        "inventory": history,
        "count": len(history)
    }


@app.get("/api/alerts")
async def get_alerts(
    limit: int = Query(10, ge=1, le=100),
    acknowledged: bool = Query(False)
):
    """
    Get recent alerts.
    """
    alerts = db_manager.get_recent_alerts(limit=limit, acknowledged=acknowledged)
    return {
        "alerts": alerts,
        "count": len(alerts)
    }


@app.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: int):
    """
    Mark alert as acknowledged.
    """
    try:
        db_manager.acknowledge_alert(alert_id)
        return {"status": "success", "alert_id": alert_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/model/info")
async def get_model_info():
    """
    Get model information and metrics.
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return detector.get_model_info()


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv('API_PORT', 8000))
    host = os.getenv('API_HOST', '0.0.0.0')
    
    print(f"\n🚀 Starting Warehouse Vision API on http://{host}:{port}")
    print(f"📖 API docs: http://{host}:{port}/docs")
    print(f"🔄 ReDoc: http://{host}:{port}/redoc\n")
    
    uvicorn.run(app, host=host, port=port, reload=True)
