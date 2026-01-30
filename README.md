# 🤟 Gesture Detection — Indian Sign Language (ISL)

![License](https://img.shields.io/github/license/PradyumnaPrasad/Gesture_Detection?style=flat-square) ![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square) ![Repo Stars](https://img.shields.io/github/stars/PradyumnaPrasad/Gesture_Detection?style=flat-square)

A compact and efficient real-time gesture recognition project using MediaPipe hand landmarks and a lightweight Dense Neural Network to classify Indian Sign Language (A–Z, 1–9).

---

## 🚀 Highlights

- **Real-time predictions** from webcam feed ✅
- **MediaPipe hand landmarks** (21 keypoints → 63 features) for robust pose representation ✋
- **Small, fast Dense model** for easy training and inference ⚡
- Clear scripts for **preprocessing**, **training**, and **inference** 🧩

> Tip: This repo is ideal for quick experimentation and demos (education, accessibility, prosthetic control prototyping).

---

## 📋 Quick Start (Windows)

1. Clone the repo:

```bash
git clone https://github.com/PradyumnaPrasad/Gesture_Detection.git
cd Gesture_Detection
```

2. Create & activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the demo:

```bash
python src/realtime_demo.py
```

---

## 🧭 Project Structure

```
GestureDetection/
├── data/            # raw images grouped by class (A, B, ..., 1, 2, ...)
├── processed/       # preprocessed landmarks: sequences.npy, labels.npy
├── models/          # saved model and class names
├── src/             # core scripts: config.py, preprocess_data.py, train_model.py, realtime_demo.py
├── main.py
├── pyproject.toml
└── README.md
```

---

## 🔧 Common Commands

- Preprocess raw images into landmark sequences:

```bash
python src/preprocess_data.py
```

- Train the model:

```bash
python src/train_model.py
```

- Run real-time demo:

```bash
python src/realtime_demo.py
```

---

## 📐 How it works (short)

1. MediaPipe extracts 21 hand landmarks (x,y,z) → 63 features per frame.
2. Features are saved into sequences and labels (`processed/`).
3. A Dense neural network (several fully connected layers + dropout) classifies gestures.
4. The demo smooths predictions over a short window for stability.

---

## 💡 Tips & Notes

- For best results: good lighting and a plain background help MediaPipe detect hands well.
- If accuracy is low: increase dataset size, augment data, or adjust training hyperparameters in `src/config.py`.
- To speed up inference: run on a machine with GPU-supported TensorFlow or reduce model size.

---

## 🎯 Contributing

Contributions are welcome! Please:
1. Fork the repo
2. Create a branch (feature/your-feature)
3. Commit & push
4. Open a pull request

---

## 📸 Demo / Screenshot

Add a short GIF or screenshot at `docs/demo.gif` or `docs/screenshot.png` and reference it here:

![Demo placeholder](docs/demo.gif)

---

## ⚖️ License

This project is licensed under the **MIT License** — see `LICENSE` for details.

---

If you'd like, I can also add a small GIF placeholder file, or create a short `docs/` README with contribution and labeling guidelines. Would you like me to add a demo GIF placeholder or a CONTRIBUTING guide next? ✨
