# EdgeDrive AI: Edge Case Detection in Autonomous Driving

## 📌 Project Overview
This project develops a deep learning model to detect edge-case scenarios in autonomous driving environments. Edge cases include conditions such as blur, noise, and low visibility, where self-driving systems may struggle to make accurate decisions.

The goal is to classify driving images into:
- **Normal conditions**
- **Edge-case conditions**

This helps improve the safety and reliability of autonomous systems.

---

## 📊 Dataset
- Source: Kaggle – 100K Vehicle Dashcam Dataset  
- Subset used: ~4,200 images total  
  - ~2,100 normal images  
  - ~2,100 edge-case images  

### Edge-case generation:
Synthetic transformations were applied to simulate challenging conditions:
- Gaussian blur  
- Brightness reduction  
- Noise addition  

The dataset is balanced across both classes to prevent bias.

---

## 🧠 Model
A **Convolutional Neural Network (CNN)** was used for classification.

### Architecture:
- Convolutional layers (feature extraction)
- Max pooling layers (dimensionality reduction)
- Dense layers (classification)
- Dropout layer (reduce overfitting)

### Training details:
- Optimizer: Adam  
- Loss function: Binary Crossentropy  
- Train/Validation split: 80/20  
- Epochs: 5  

---

## 📈 Results
The model achieved approximately:

- **Validation Accuracy:** ~90.5%

### Confusion Matrix:

- 385 edge cases correctly classified  
- 392 normal images correctly classified  
- 777 correct predictions out of 858 validation samples  

### Key Observations:
- Strong overall performance  
- Slightly better at detecting normal images than edge cases  
- Some edge cases are missed, which is important for safety considerations  

---

## 📉 Visualizations
The project includes:
- Accuracy over epochs  
- Loss over epochs  
- Confusion matrix heatmap  
- Class distribution plot  

---

## ⚠️ Limitations
- Edge cases are **synthetically generated**, not real-world  
- Model may not capture full complexity of real driving scenarios  

---

## 🚀 Future Improvements
- Use real-world edge-case datasets  
- Experiment with deeper CNN architectures  
- Try transfer learning (ResNet, EfficientNet)  
- Improve robustness to subtle distortions  

---

---

## 🔧 Technologies Used
- Python  
- TensorFlow / Keras  
- NumPy  
- Matplotlib  
- Seaborn  
- Scikit-learn  

---

## 📚 References
- Kaggle: 100K Vehicle Dashcam Dataset  
- TensorFlow Documentation  
- Keras ImageDataGenerator Documentation  
- Seaborn Visualization Library  
- Scikit-learn (Confusion Matrix)

---

## 🎯 Conclusion
This project demonstrates that CNN-based models can effectively detect edge-case scenarios in driving environments with high accuracy. Detecting such scenarios is crucial for improving the safety of autonomous driving systems.

---
