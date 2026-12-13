# Visual Assistance System for the Visually Impaired (Course Project Archive, 2024-2025)

Course archive for the undergraduate **Electronic Technology Innovation & Practice** course at Shanghai University, centered on a real-time **Visual Assistance System for the Visually Impaired** built with **YOLOv8**, **ONNX Runtime**, **OpenCV**, and **Gradio**.

## Main Project (`prog.1/` & `gradio_final.py`)

- **Real-Time Detection**: Object detection pipeline using YOLOv8 (`YOLO_test.py`, `YOLO_video.py`, `prog.1/final.py`) with ONNX Runtime inference (`onnxruntime`) and OpenCV preprocessing.
- **Distance Estimation & Audio Guidance**: Distance estimation (`prog.1/distance_det.py`), voice feedback (`prog.1/voice_rep.py`), and interactive web UI (`prog.1/gradio_final.py`, `gradio_final.py`, `prog.1/UI_design/`).

## Additional Course Lab Modules

- **CNN Classification (`1.py`, `LeNet_net.py`, `VGG16_net.py`, `VGG16 run_train.py`, `DataRead.py`)**: PyTorch training and data-augmentation pipelines for 3-class egg defect classification (`crack`, `empty`, `good` under `data/egg_info/`).
- **Computer Vision & Markers (`aruco_test.py`)**: OpenCV ArUco marker detection experiments.
- **LLM & LangChain Exercises (`langchain_1.py`, `langchain_2.py`, `llm_learn.py`, `2spring/transformer1.py`)**: Exploratory coursework on prompt chunking, LangChain workflows, and Transformer basics.

## Notes

Large model weights (`pth/`, `*.pth`, `*.pt`) and test videos (`video/`, `*.mp4`) are excluded from version control via `.gitignore`.
