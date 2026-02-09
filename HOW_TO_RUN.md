# Warehouse Vision System - Running Guide

## Prerequisites

1. Python 3.8 or higher
2. Trained YOLOv8 model weights (from Colab notebook)

## Installation

```powershell
# Navigate to project
cd "c:\Users\anike\Documents\Data Science\warehouse-vision-system"

# Install dependencies
pip install -r requirements.txt
```

## Training the Model (First Time Setup)

1. Open Google Colab: https://colab.research.google.com/
2. Upload `notebooks/train_yolov8_colab.ipynb`
3. **Enable GPU**: Runtime → Change runtime type → Hardware accelerator: T4 GPU
4. Run all cells (takes ~30-45 minutes)
5. Download the following files from Colab:
   - `warehouse_yolov8n_best.pt` → Save to `models/weights/`
   - `model_config.yaml` → Save to `models/configs/`
   - `metrics.txt` → Save to `models/`

## Running the Application

### Option 1: Full Stack (Recommended)

Open **TWO** PowerShell windows:

**Window 1 - Start API:**
```powershell
cd "c:\Users\anike\Documents\Data Science\warehouse-vision-system"
python -m uvicorn src.api.main:app --reload
```

**Window 2 - Start Dashboard:**
```powershell
cd "c:\Users\anike\Documents\Data Science\warehouse-vision-system"
streamlit run src/dashboard/app.py
```

Then open your browser:
- Dashboard: http://localhost:8501
- API Docs: http://localhost:8000/docs

### Option 2: API Only

```powershell
cd "c:\Users\anike\Documents\Data Science\warehouse-vision-system"
python src/api/main.py
```

Access API documentation at: http://localhost:8000/docs

### Option 3: Test Detection Script

```powershell
cd "c:\Users\anike\Documents\Data Science\warehouse-vision-system"
python src/detection/detector.py
```

## Troubleshooting

### Model Not Found Error

If you see `Model not found at models/weights/warehouse_yolov8n_best.pt`:

1. Make sure you've completed the Colab training
2. Download model weights from Colab
3. Place in `models/weights/` folder
4. Verify path in `.env` file

### Import Errors

```powershell
pip install -r requirements.txt --upgrade
```

### Port Already in Use

If port 8000 or 8501 is busy:

**For API (port 8000):**
```powershell
# Edit .env file, change API_PORT to 8001
python -m uvicorn src.api.main:app --port 8001 --reload
```

**For Dashboard (port 8501):**
```powershell
streamlit run src/dashboard/app.py --server.port 8502
```

## Quick Test

1. Place a test image in `data/processed/test_image.jpg`
2. Run:

```powershell
python -c "from src.detection import WarehouseDetector; import cv2; d = WarehouseDetector('models/weights/warehouse_yolov8n_best.pt'); img = cv2.imread('data/processed/test_image.jpg'); dets, _ = d.detect(img); print(f'Detected {len(dets)} items')"
```

## Next Steps

1. Upload a warehouse image in the dashboard
2. Try the detection feature
3. Set expected inventory and compare
4. Check the alert center for notifications

Enjoy your warehouse vision system! 📦🔍
