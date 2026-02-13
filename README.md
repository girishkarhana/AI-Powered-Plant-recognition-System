# 🌿 PhotosynthAI – AI Powered Plant Recognition System

## 📌 Project Overview

PhotosynthAI is an Artificial Intelligence–based plant identification and health assessment system.  
The application allows users to upload an image of any plant part (leaf, flower, fruit, etc.) and automatically:

- Identifies the plant species  
- Predicts the growth stage  
- Detects possible diseases  

The system integrates deep learning models with a responsive web interface built using Flask, HTML, CSS, and Bootstrap.

---

## 🎯 Objectives

- Build an AI system capable of identifying plants from real images  
- Determine the growth stage using a trained YOLOv8 model  
- Detect plant diseases using a Keras deep learning model  
- Fetch scientific plant information (family, genus, description) using external APIs  
- Design a simple, responsive, and user-friendly web interface  

---

## 🛠️ Technologies Used

- **Programming Language:** Python  
- **Backend Framework:** Flask  
- **Frontend:** HTML5, CSS3, Bootstrap, JavaScript  
- **AI / ML Models:** YOLOv8 (growth stage detection), Keras CNN (disease detection)  
- **Libraries:** TensorFlow, Ultralytics, Pillow, Requests, NumPy, Pandas  
- **External APIs:** Wikipedia API / PlantNet API  

---

## 📁 Project Structure

```
plant_ai_project/
│
├── app.py
├── plant-growth-stage-classifier-yolov8x-best.pt
├── plant_disease_recog_model_pwp.keras
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── style.css
│   ├── uploads/
│   ├── aloe.jpg
│   ├── bamboo.jpg
│   └── orchid.jpg
│
└── README.md
```



---

## ⚙️ Working Methodology

### 1️⃣ Image Upload
The user uploads a plant image and selects the plant part (leaf, flower, fruit, etc.).

### 2️⃣ Model Processing
The image is processed using two AI models:

- **YOLOv8 Model** → Detects and classifies the plant’s growth stage  
- **Keras CNN Model** → Identifies whether the plant is healthy or diseased  

Flask handles model loading, inference, and result processing.

### 3️⃣ Information Retrieval
The system fetches scientific details such as:
- Scientific Name  
- Family  
- Genus  
- Description  

Using the Wikipedia API.

### 4️⃣ Result Display
The results page displays:

- Predicted species with confidence score  
- Growth stage  
- Disease status and suggested treatments  
- Scientific classification  
- Descriptive summary  

---

## 💡 Key Features

- Dual-model architecture (YOLOv8 + Keras CNN)  
- Automatic Wikipedia data extraction  
- Modern glassmorphism UI design  
- Responsive layout (desktop & mobile)  
- Structured and interactive result display  

---

## 📊 Output

- Plant species prediction with confidence percentage  
- Growth stage detection  
- Disease identification (if present)  
- Scientific classification (Family, Genus, Common Name)  
- Care guide and description  

---

## 🌱 Applications

- Agricultural research and monitoring  
- Plant nurseries and botanical studies  
- Educational institutions  
- Smart plant care assistants  

---

## 🚀 Future Improvements

- Real-time camera detection  
- Voice-based plant identification  
- Android / iOS mobile application  
- Multi-language plant descriptions  
- Satellite data integration for soil/environment analysis  

---

## 👨‍💻 Team

**Girish Karhana**  
Full-Stack Developer & AI Model Integrator  

Team Members – Model Training, API Integration & UI Design  

---

## 🏁 Conclusion

PhotosynthAI demonstrates the practical application of Artificial Intelligence in plant science.  
By combining machine learning, web development, and open data sources, the project bridges the gap between nature and technology — offering an intelligent solution for plant identification and health monitoring.
