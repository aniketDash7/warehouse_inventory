# 📦 Warehouse Inventory Vision System

AI-powered warehouse inventory management using computer vision and YOLOv8 object detection. Automatically detect, count, and track warehouse items with real-time discrepancy alerts.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-teal.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)

---

## 🌟 Features

- **🔍 Real-time Object Detection**: YOLOv8-based item detection with confidence scoring
- **📊 Inventory Comparison**: Compare detected vs expected inventory with accuracy metrics
- **🚨 Smart Alerts**: Automatic alerts for missing items, overstocking, and anomalies
- **📈 Analytics Dashboard**: Interactive visualizations with Plotly charts
- **💾 Historical Tracking**: SQLite database for inventory snapshots and trends
- **🌐 REST API**: FastAPI backend with comprehensive endpoints
- **🎨 Modern UI**: Streamlit dashboard with responsive design

---

## 🏗️ Architecture

```
┌─────────────────┐
│  Colab Training │ ← GPU-accelerated model training
└────────┬────────┘
         │ Model Weights (.pt)
         ↓
┌─────────────────────────────────────────────┐
│           Local Application                  │
│  ┌──────────────┐  ┌──────────────────────┐ │
│  │   YOLOv8     │→ │  Inventory Engine    │ │
│  │   Detector   │  │  (Comparison Logic)  │ │
│  └──────┬───────┘  └──────────┬───────────┘ │
│         │                     │              │
│         ↓                     ↓              │
│  ┌──────────────────────────────────────┐   │
│  │        FastAPI Backend               │   │
│  │  /detect  /compare  /alerts  /status │   │
│  └──────┬───────────────────────────────┘   │
│         │                                    │
│         ↓                                    │
│  ┌──────────────┐     ┌──────────────┐     │
│  │  SQLite DB   │     │  Streamlit   │     │
│  │  (Tracking)  │     │  Dashboard   │     │
│  └──────────────┘     └──────────────┘     │
└─────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone and Setup

```bash
cd "c:\Users\anike\Documents\Data Science\warehouse-vision-system"
pip install -r requirements.txt
```

### 2. Train Model (Google Colab)

1. Open [`notebooks/train_yolov8_colab.ipynb`](notebooks/train_yolov8_colab.ipynb) in Google Colab
2. Enable GPU: Runtime → Change runtime type → T4 GPU
3. Run all cells to train YOLOv8 on SKU-110K dataset
4. Download trained weights: `warehouse_yolov8n_best.pt`

**Expected Training Time**: 30-45 minutes on T4 GPU

### 3. Add Model to Project

```bash
# Place downloaded weights in models/weights/
# Your .env file already points to: models/weights/warehouse_yolov8n_best.pt
```

### 4. Run the Application

#### Option A: Full Stack (API + Dashboard)

```bash
# Terminal 1: Start API
python -m uvicorn src.api.main:app --reload

# Terminal 2: Start Dashboard
streamlit run src/dashboard/app.py
```

#### Option B: API Only

```bash
python src/api/main.py
# Access API docs: http://localhost:8000/docs
```

#### Option C: Dashboard Only (requires API running)

```bash
streamlit run src/dashboard/app.py
# Access dashboard: http://localhost:8501
```

---

## 📖 Usage Guide

### Live Detection

1. Navigate to **🔍 Live Detection** page
2. Upload warehouse/shelf image
3. Adjust confidence threshold (default: 0.3)
4. Click **Detect Items**
5. View detected items with bounding boxes and counts
6. Download results as JSON

### Inventory Comparison

1. Go to **📊 Inventory Dashboard** → **Compare Inventory**
2. Set expected inventory quantities
3. Enter location (e.g., "Aisle-A-Shelf-1")
4. Upload current state image
5. Click **Compare Inventory**
6. View discrepancy report with:
   - Accuracy percentage
   - Missing items
   - Overstocked items
   - Item-by-item breakdown

### Alert Management

1. Visit **🚨 Alert Center**
2. View active alerts sorted by severity
3. Filter by acknowledged/unacknowledged
4. Click **Acknowledge** to dismiss alerts

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API status and info |
| `/api/health` | GET | Health check |
| `/api/detect` | POST | Detect items in image |
| `/api/inventory/compare` | POST | Compare inventory |
| `/api/inventory/status` | GET | Get inventory status |
| `/api/alerts` | GET | Get recent alerts |
| `/api/alerts/{id}/acknowledge` | POST | Acknowledge alert |
| `/api/model/info` | GET | Model metadata |

### Example: Detection API

```python
import requests

with open('warehouse_image.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/api/detect', files=files)
    result = response.json()
    
print(f"Detected {result['count']} items")
for det in result['detections']:
    print(f"  - {det['class_name']}: {det['confidence']:.2%}")
```

---

## 🧪 Testing

### Unit Tests

```bash
pytest tests/ -v
```

### Manual Testing

1. Place test images in `data/processed/`
2. Run detector directly:

```python
from src.detection import WarehouseDetector
import cv2

detector = WarehouseDetector('models/weights/warehouse_yolov8n_best.pt')
image = cv2.imread('data/processed/test_image.jpg')
detections, annotated = detector.detect(image, return_annotated=True)

print(f"Detected {len(detections)} items")
cv2.imwrite('output_annotated.jpg', annotated)
```

---

## 📁 Project Structure

```
warehouse-vision-system/
├── data/
│   ├── raw/               # Original images
│   ├── processed/         # Preprocessed images
│   └── annotations/       # Label files
├── models/
│   ├── weights/           # Model checkpoints (.pt files)
│   └── configs/           # Model configurations
├── src/
│   ├── detection/
│   │   ├── __init__.py
│   │   └── detector.py    # YOLOv8 wrapper
│   ├── core/
│   │   ├── __init__.py
│   │   ├── inventory_engine.py   # Comparison logic
│   │   └── database.py           # SQLAlchemy ORM
│   ├── api/
│   │   └── main.py        # FastAPI backend
│   └── dashboard/
│       └── app.py         # Streamlit frontend
├── notebooks/
│   └── train_yolov8_colab.ipynb  # Colab training notebook
├── tests/
│   └── test_detection.py
├── .env                   # Configuration
├── requirements.txt
└── README.md
```

---

## ⚙️ Configuration

Edit `.env` file:

```bash
# Model Configuration
MODEL_PATH=models/weights/warehouse_yolov8n_best.pt
CONFIDENCE_THRESHOLD=0.3
IOU_THRESHOLD=0.45
DEVICE=cpu  # or 'cuda' if GPU available locally

# Database
DATABASE_URL=sqlite:///warehouse.db

# API
API_HOST=0.0.0.0
API_PORT=8000

# Dashboard
DASHBOARD_PORT=8501

# Inventory Thresholds
LOW_STOCK_THRESHOLD=0.1
OVERCROWDING_THRESHOLD=0.9
```

---

## 🎯 Model Performance

After training on SKU-110K subset (1000 images, 50 epochs):

| Metric | Value |
|--------|-------|
| mAP50 | 0.XXX |
| mAP50-95 | 0.XXX |
| Precision | 0.XXX |
| Recall | 0.XXX |

*Note: Replace with your actual metrics after training*

---

## 🛠️ Tech Stack

- **Computer Vision**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Backend**: [FastAPI](https://fastapi.tiangolo.com/)
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Database**: SQLAlchemy + SQLite
- **Visualization**: Plotly, OpenCV
- **Training**: Google Colab (T4 GPU)

---

## 📊 Dataset

**SKU-110K Dataset** (subset)
- 1,000 densely packed retail shelf images
- 110K+ store keeping unit (SKU) categories
- Converted to YOLO format for training

Alternative datasets:
- RP2K (retail product recognition)
- GroZi-120 (grocery products)
- Custom warehouse images

---

## 🔄 Workflow

1. **Train Model** (Colab):
   - Run `train_yolov8_colab.ipynb`
   - Download `warehouse_yolov8n_best.pt`

2. **Deploy Locally**:
   - Place weights in `models/weights/`
   - Start API and dashboard
   - Upload images for detection

3. **Monitor**:
   - View alerts in dashboard
   - Track inventory history
   - Analyze accuracy trends

---

## 🚧 Future Enhancements

- [ ] Multi-class detection (different product types)
- [ ] Video stream processing (real-time camera feed)
- [ ] 3D warehouse mapping
- [ ] Mobile app integration
- [ ] Docker containerization
- [ ] Cloud deployment (AWS/GCP)
- [ ] Advanced anomaly detection (ML-based)
- [ ] Barcode/QR code integration

---

## 🤝 Contributing

This is a portfolio project. Suggestions welcome!

---

## 📝 License

MIT License - Educational/Portfolio Project

---

## 🙋 About

Developed as a supply chain & logistics ML project inspired by:
- **Dexory**: Warehouse digital twins and autonomous robots
- **Walmart**: AI-powered route optimization & logistics

**Technologies Demonstrated**:
- Computer vision (YOLOv8)
- Object detection & tracking
- REST API development
- Full-stack ML application
- Real-time data processing
- Interactive dashboards

---

## 📧 Contact

Built by Aniket
- Portfolio: [Your Portfolio Link]
- LinkedIn: [Your LinkedIn]
- GitHub: [Your GitHub]

---

**⭐ If this project helped you, give it a star!**
