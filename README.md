# Visual Assistance System for the Visually Impaired (Course Project Archive, 2024-2025)

Undergraduate **Electronic Technology Innovation & Practice** course archive at Shanghai University, centered on a real-time **Visual Assistance System for the Visually Impaired** built with **YOLOv8**, **ONNX Runtime**, **OpenCV**, **Whisper/pyttsx3**, and **Gradio**.

## Repository Structure

```text
.
├── visual_assistance/                 # Main project: visual assistance prototype
│   ├── app_final.py                   # Full integrated app (YOLOv8 + Ollama + TTS + Gradio)
│   ├── gradio_demo.py                 # Gradio interactive detection & voice UI
│   ├── gradio_simple.py               # Minimal YOLOv8 + Gradio web prototype
│   ├── distance_det.py                # Monocular distance estimation module
│   ├── voice_rep.py                   # Whisper ASR & pyttsx3 voice feedback
│   ├── polyglotte_NER.py              # Multilingual detection & Transformers translation
│   ├── config.ini / config1.ini       # Runtime configuration
│   ├── UI_design/                     # Web UI frontend draft (HTML/CSS/JS)
│   ├── onnx_inference/                # Standalone YOLOv8 ONNX Runtime image/video scripts
│   └── experiments/                   # Threading, socket, and FastAPI iteration prototypes
├── course_labs/                       # Accompanying course lab modules
│   ├── cnn_egg_classification/        # PyTorch LeNet & VGG16 3-class egg defect classifier
│   ├── llm_langchain/                 # LangChain, Ollama PDF chunking, and Transformer basics
│   └── cv_and_3d/                     # OpenCV ArUco marker & 3D mesh/G-code exercises
├── data/                              # Egg classification dataset (train/test splits)
└── sample_assets/                     # Sample test images and audio clips
```

## Main Project Highlights (`visual_assistance/`)

- **Real-Time Object Detection**: YOLOv8 inference via Ultralytics and standalone **ONNX Runtime** (`onnx_inference/YOLO_video.py`, `YOLO_test.py`) with OpenCV preprocessing.
- **Distance Estimation & Audio Guidance**: Combines object bounding boxes with distance estimation (`distance_det.py`), offline text-to-speech (`pyttsx3`), and Whisper speech input (`voice_rep.py`), wrapped in a **Gradio** interface (`app_final.py`, `gradio_demo.py`).

## Notes

Large model weights (`pth/`, `*.pth`, `*.pt`) and test videos (`video/`, `*.mp4`) are excluded via `.gitignore`.
