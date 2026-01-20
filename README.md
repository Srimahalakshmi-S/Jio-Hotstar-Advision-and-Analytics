# 🎯 AI-Based Brand Exposure Analytics

An AI-powered system that analyzes brand visibility in sports broadcast videos (cricket matches) using deep learning and data analytics. The project detects brand logos frame-by-frame, stores detection data in a database, and generates interactive visual insights to measure sponsor exposure.

---

## 📌 Project Overview

In modern sports broadcasting, brand visibility plays a crucial role in sponsorship valuation. This project automates the process of measuring brand exposure by applying computer vision techniques to video streams.

The system processes cricket match videos, detects brand logos using a YOLO object detection model, and provides analytical dashboards showing brand appearance counts and exposure share.

---

## 🚀 Features

- 🎥 Video-based brand logo detection  
- 🧠 YOLO deep-learning model for object detection  
- 🗄 PostgreSQL database for storing detection data  
- 📊 Interactive analytics dashboard using Streamlit & Plotly  
- 📈 Brand appearance count and exposure share visualization  
- 💡 Clean and user-friendly UI with custom color themes  

---

## 🛠️ Tech Stack

| Component | Technology |
|---------|------------|
| Programming Language | Python |
| Object Detection | YOLO (Ultralytics) |
| Video Processing | OpenCV |
| Database | PostgreSQL |
| Web App Framework | Streamlit |
| Visualization | Plotly |
| Environment Management | Python venv |

---

## 🧩 System Architecture

1. Upload cricket match video  
2. Extract frames using OpenCV  
3. Detect brand logos using YOLO  
4. Store detection details in PostgreSQL  
5. Generate analytics and visual insights  
6. Display results on Streamlit dashboard  

---

## 📊 Analytics Provided

- **Brand Appearance Count**  
  Number of frames in which each brand appears.

- **Brand Exposure Share**  
  Percentage contribution of each brand to total visibility.

These insights help evaluate sponsor prominence and brand exposure during the match.
