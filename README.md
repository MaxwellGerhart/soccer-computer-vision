# Soccer Computer Vision - AI-Powered Football Analytics

An AI-powered computer vision system for tracking football players, identifying teams, and calculating professional-grade physical metrics using YOLO, K-Means, and Perspective Transformation.

## 🚀 Current Phase: Phase 1 - Object Detection & Custom Training

This phase focuses on robustly identifying all entities on the pitch:
- Players
- Goalkeepers
- Referees
- Ball

## 📁 Project Structure

```
soccer-computer-vision/
├── config/                  # Configuration files
│   ├── __init__.py
│   └── settings.yaml        # Main configuration
├── src/
│   ├── detection/           # Object detection module
│   │   ├── __init__.py
│   │   ├── detector.py      # YOLO-based detector
│   │   └── utils.py         # Visualization utilities
│   ├── data/                # Data handling utilities
│   │   ├── __init__.py
│   │   ├── annotation.py    # Annotation conversion
│   │   └── dataset.py       # Dataset management
│   ├── training/            # Model training
│   │   ├── __init__.py
│   │   └── trainer.py       # YOLO trainer
│   └── inference/           # Batch processing
│       ├── __init__.py
│       └── batch_processor.py
├── data/
│   ├── raw/                 # Input videos/images
│   ├── processed/           # Processed data
│   └── annotations/         # Annotation files
├── main.py                  # CLI entry point
├── requirements.txt         # Python dependencies
└── README.md
```

## 🛠 Installation

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended)

### Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd soccer-computer-vision
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 🎯 Usage

### Quick Detection (Pre-trained Model)

Run detection on a video using the pre-trained YOLO model:

```bash
python main.py detect --video path/to/match.mp4 --show
```

Run detection on an image:

```bash
python main.py detect --image path/to/frame.jpg --output results/
```

### Custom Model Training

#### 1. Extract frames from video for annotation

```bash
python main.py extract --video match.mp4 --output frames/ --rate 30
```

#### 2. Annotate frames

Use a tool like [LabelImg](https://github.com/heartexlabs/labelImg) or [CVAT](https://cvat.ai/) to annotate the extracted frames with bounding boxes for:
- `player` (class 0)
- `goalkeeper` (class 1)
- `referee` (class 2)
- `ball` (class 3)

Save annotations in YOLO format.

#### 3. Split dataset

```bash
python main.py split --images data/images --labels data/labels --output data/split
```

#### 4. Train the model

```bash
python main.py train --data data/split/dataset.yaml --epochs 100 --batch 16
```

#### 5. Validate the model

```bash
python main.py validate --weights runs/train/exp/weights/best.pt --data data/split/dataset.yaml
```

#### 6. Export for deployment

```bash
python main.py export --weights runs/train/exp/weights/best.pt --format onnx
```

## ⚙️ Configuration

Edit `config/settings.yaml` to customize:

```yaml
model:
  name: "yolov8m"        # Model size (n, s, m, l, x)
  confidence: 0.5        # Detection threshold
  device: "cuda"         # cuda or cpu

training:
  epochs: 100
  batch_size: 16
  img_size: 640
```

## 📊 Python API

```python
from src.detection import SoccerDetector, draw_detections
from src.inference import VideoProcessor
import cv2

# Initialize detector
detector = SoccerDetector(confidence=0.5)

# Detect on single image
image = cv2.imread("frame.jpg")
detections = detector.detect(image)

print(f"Players: {len(detections['players'])}")
print(f"Ball found: {detections['ball'] is not None}")

# Visualize
annotated = draw_detections(image, detections)
cv2.imwrite("result.jpg", annotated)

# Process video
processor = VideoProcessor(detector=detector)
stats = processor.process_video("match.mp4")
```

## 🔮 Future Phases

- **Phase 2**: Multi-Object Tracking (ByteTrack/BoT-SORT)
- **Phase 3**: Team Classification (K-Means Clustering)
- **Phase 4**: Camera Motion & Geometric Mapping
- **Phase 5**: Analytics & Visualization

## 📦 Tech Stack

- **Language**: Python 3.10+
- **CV/ML**: OpenCV, PyTorch, Ultralytics YOLO
- **Math**: NumPy, Scikit-Learn
- **CLI**: Click

## 📝 License

MIT License
