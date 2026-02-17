# Bone Fracture Detection using Deep Learning + Flask

## 📌 Project Overview

This project is an AI-powered medical imaging system that detects bone fractures from X-ray images using a Deep Learning Convolutional Neural Network (CNN). The trained model is integrated into a Flask web application that allows users to upload an X-ray image and receive instant predictions.

The goal of the project is to assist doctors, medical students, and healthcare workers by providing a quick preliminary screening tool for fracture identification.

---

## 🚀 Features

* Upload X-ray images via web interface
* Automatic fracture classification
* Real-time prediction using trained model
* Clean and simple UI using Flask
* Fast inference time
* Supports JPG / PNG images

---

## 🧠 Model Approach

1. Collected and preprocessed X-ray images (resizing, normalization, augmentation)
2. Trained a Convolutional Neural Network (CNN) for fracture classification
3. Evaluated model using accuracy and loss metrics
4. Saved trained model and integrated into Flask backend for real-time predictions

---

## 🛠️ Tech Stack

**Machine Learning / AI**

* Python
* TensorFlow / Keras
* NumPy
* OpenCV
* Matplotlib

**Web Development**

* Flask
* HTML
* CSS
* JavaScript

---

## 📂 Project Structure

```
Bone-Fracture-Detection/
│
│── bone_Fracture_model.keras
│
│── static/
│   └── uploaded_images/
│
│── templates/
│   ├── index.html
│   └── result.html
│
│── app.py
│── requirements.txt
│── train_model.ipynb
│── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```
git clone https://github.com/kg0420/Bone-Fracture-Detection.git
cd Bone-Fracture-Detection
```

### 2️⃣ Create virtual environment (recommended)

```
python -m venv venv
venv\\Scripts\\activate      # Windows
source venv/bin/activate       # Linux/Mac
```

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 4️⃣ Run the Flask App

```
python app.py
```

Open browser:

```
http://127.0.0.1:5000/
```

---

## 🖥️ Usage

1. Open the web application
2. Upload an X-ray image
3. Click Predict
4. View result: Fracture / Normal

---

## 📊 Model Performance

* Achieved high classification accuracy on validation dataset
* Robust to noise due to augmentation
* Fast inference (<1 second per image)

---

## 🔮 Future Improvements

* Multi-class fracture detection (type of fracture)
* Mobile application deployment
* Integration with hospital systems
* Grad-CAM visualization for explainability
* Cloud deployment (AWS / Render)

---

## 👨‍💻 Author

**Krish Gupta**
Computer Engineering Student
Machine Learning & AI Enthusiast

---

## 📜 License

This project is for educational and research purposes only and not intended for medical diagnosis without profess
