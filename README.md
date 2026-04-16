🧠 Multimodal Deepfake Detection using CNN, FFT and Transformer
This project presents a deepfake detection pipeline that combines spatial, frequency, and contextual features to identify manipulated videos. The system leverages CNN (ResNet), FFT-based frequency analysis, and Transformer architecture for robust classification of real vs fake content.

📌 Overview
Deepfake content is becoming increasingly realistic and difficult to detect using traditional methods. This project addresses this challenge by integrating multiple feature domains:

Spatial Features → Extracted using CNN (ResNet)
Frequency Features → Captured using Fast Fourier Transform (FFT)
Contextual Features → Modeled using Transformer

This multimodal approach improves robustness and generalization.

⚙️ Pipeline
Video → Frame Extraction → Preprocessing → FFT → CNN → Transformer → Classification

📂 Project Structure
README.md
requirements.txt

src/
├── dataset.py
├── preprocessing.py
├── fft.py
├── model.py
├── train.py

notebooks/
└── training.ipynb

📊 Results
Validation Accuracy: 84.38%
F1 Score: 0.8485

The model demonstrates strong performance and good generalization despite limited dataset size.

📈 Visual Results


Accuracy Graph → ![alt text](image.png)
Loss Graph → ![alt text](image-1.png)
Confusion Matrix → ![alt text](image-2.png)
Grad-CAM → ![alt text](image-3.png)

🛠️ Setup
Create environment:

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

OR (Conda):

conda create -n deepfake_env python=3.11 -y
conda activate deepfake_env
pip install -r requirements.txt

▶️ Usage
Data Preparation:
Run notebook cells to create subset, extract frames, and generate processed dataset

Training:
python src/train.py

Inference:
Use notebook to load trained model, predict real/fake, and visualize outputs

🧠 Model Architecture
CNN (ResNet) → Extract spatial features
FFT Module → Capture frequency artifacts
Transformer Encoder → Learn contextual relationships across frames
Classifier → Binary classification (Real vs Fake)

⚠️ Notes
Dataset and trained model weights are not included due to GitHub size limitations
The project is designed for academic and experimental purposes
Performance can be improved with larger datasets and longer training

🚀 Future Improvements
Add temporal modeling using video-level transformers
Use larger datasets (FaceForensics++, DFDC)
Optimize for real-time detection
Deploy as web application