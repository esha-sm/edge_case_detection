This project develops a deep learning model to detect edge-case scenarios in autonomous driving environments. Edge cases include conditions such as blur, noise, and low visibility, where self-driving systems may struggle to make accurate decisions.

The goal is to classify driving images into:
- **Normal conditions**
- **Edge-case conditions**

This helps improve the safety and reliability of autonomous systems.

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


## What's Next
- Experiment with deeper CNN architectures  
- Try transfer learning (ResNet, EfficientNet)


## References
- Kaggle: 100K Vehicle Dashcam Dataset  
- TensorFlow Documentation  
- Keras ImageDataGenerator Documentation  
- Seaborn Visualization Library  
- Scikit-learn (Confusion Matrix)

---

## 🎯 Conclusion
This project demonstrates that CNN-based models can effectively detect edge-case scenarios in driving environments with high accuracy. Detecting such scenarios is crucial for improving the safety of autonomous driving systems.

---
