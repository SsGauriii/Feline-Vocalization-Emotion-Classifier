# 🐱 Feline Vocalization Emotion Classifier

> *Because cats won't tell you in English.*  
> Drop a meow, visualize the pitch, and decode what your cat is really trying to say.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Visit_Site-ff6b4a?style=for-the-badge)](https://ssgauriii.github.io/Feline-Vocalization-Emotion-Classifier/)
![Accuracy](https://img.shields.io/badge/Accuracy-85%25-10b981?style=for-the-badge)
![Prep Time](https://img.shields.io/badge/Manual_Prep--40%25-f59e0b?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-Librosa_%7C_Scikit--learn-3776ab?style=for-the-badge)

---

## ✨ What It Does

Ever wondered if that 3 AM meow means *"feed me"*, *"pet me"*, or *"I am about to knock this glass off the table"*?

**Feline Vocalization Emotion Classifier** turns raw `.wav` cat vocalizations into instant mood predictions and interactive pitch visuals:

- **Drag & Drop Audio Upload:** Upload any `.wav` clip directly in the browser (no setup required for the web demo).
- **Emotion Decoding:** Classifies meows into **Intense / Angry**, **Single Call**, or **Comfort / Relaxed** with a confidence score.
- **Pitch Pattern Visualization:** Interactive Chart.js curve showing pitch movement over time, paired with average pitch, duration, and intensity stats.
- **ML Pipeline:** Built with **Librosa (MFCC feature extraction)** and **Scikit-learn**, achieving **85% classification accuracy** while automating preprocessing to cut manual prep time by **40%**.

---

## 📊 Pitch Range Guide

| Mood | Pitch Range | Vibe |
| :--- | :--- | :--- |
| 😾 **Intense / Angry** | `800+ Hz` | Very high-pitched, sharp, warning energy |
| 🐱 **Single Call** | `700 – 800 Hz` | Medium-high pitched, likely attention-seeking |
| 😻 **Comfort / Relaxed** | `< 700 Hz` | Low-pitched, smooth, calm and content |

---

## 🗂️ Inside This Repo

```text
Feline-Vocalization-Emotion-Classifier/
├── index.html                  # Live Cat Emotion Detector web app (Tailwind + Chart.js)
├── train_emotion_classifier.py # ML training pipeline (Librosa MFCC + Scikit-learn)
├── pitch_analysis.py           # Pitch extraction and audio analysis script
├── emotion_model.pkl           # Trained classification model
├── *.wav / *.mp3               # Sample cat vocalization audio clips for testing
└── step1–step4_*.txt           # Exploration, feature extraction, training & prediction notes
