# Handwritten Digit Recognition using CNN

A deep learning project that recognizes handwritten digits (0-9) using Convolutional Neural Networks on the MNIST dataset.

## Overview

This project implements a CNN-based classifier that achieves **99.31% validation accuracy** on the MNIST dataset through data augmentation techniques. The model can accurately identify handwritten digits with minimal overfitting.

## Features

- **CNN Architecture**: Multi-layer convolutional neural network with dropout regularization
- **Data Augmentation**: Rotation, shifting, and zooming techniques to improve generalization
- **Comprehensive Evaluation**: Confusion matrix, classification reports, and misclassification analysis
- **Visualization**: Training curves, sample predictions, and augmented data examples

## Requirements

```
numpy
pandas
seaborn
matplotlib
tensorflow
scikit-learn
```

Install dependencies:
```bash
pip install numpy pandas seaborn matplotlib tensorflow scikit-learn
```

## Dataset

The project uses the **MNIST dataset**, which contains:
- 60,000 training images
- 10,000 test images
- 28x28 pixel grayscale images
- 10 classes (digits 0-9)

The dataset is automatically downloaded via TensorFlow/Keras.

## Model Architecture

```
Conv2D (32 filters, 3x3) → ReLU → MaxPooling (2x2)
Conv2D (64 filters, 3x3) → ReLU → MaxPooling (2x2)
Flatten
Dense (128 units) → ReLU → Dropout (0.3)
Dense (10 units) → Softmax
```

**Parameters:**
- Optimizer: Adam
- Loss: Categorical Crossentropy
- Batch Size: 64
- Epochs: 10 (initial), 12 (with augmentation)

## Results

### Without Data Augmentation
- Training Accuracy: ~99.5%
- Validation Accuracy: **99.17%**
- Validation Loss: 0.0283

### With Data Augmentation
- Training Accuracy: ~98.8%
- Validation Accuracy: **99.31%**
- Validation Loss: **0.0220**

Data augmentation improved generalization by reducing overfitting, resulting in better performance on unseen data.

## Usage

### Training the Model

```python
python hand_character_recogonition.py
```

The script will:
1. Load and preprocess the MNIST dataset
2. Build the CNN model
3. Train with and without data augmentation
4. Display accuracy/loss curves
5. Show confusion matrix and classification report
6. Save the trained model as `handwritten_digit_model.keras`

### Loading the Saved Model

```python
from tensorflow.keras.models import load_model

model = load_model('handwritten_digit_model.keras')
```

## Project Structure

```
.
├── hand_character_recogonition.py    # Main script
├── handwritten_digit_model.keras      # Saved model (generated after training)
└── README.md                          # This file
```

## Visualizations

The project generates several visualizations:

1. **Sample Training Images**: 16 random digits from the training set
2. **Accuracy & Loss Curves**: Training vs validation performance over epochs
3. **Confusion Matrix**: Heatmap showing prediction accuracy per class
4. **Misclassified Examples**: Visual analysis of incorrect predictions
5. **Augmented Samples**: Examples of augmented training data

## Data Augmentation Techniques

- **Rotation**: ±10 degrees
- **Width Shift**: 10% of image width
- **Height Shift**: 10% of image height
- **Zoom**: 10% zoom range

## Key Insights

- The model achieves excellent generalization with minimal overfitting
- Data augmentation reduces validation loss and improves accuracy
- The confusion matrix shows strong performance across all digit classes
- Most misclassifications occur with visually similar digits (e.g., 4 vs 9, 3 vs 5)

## Future Improvements

- Experiment with deeper architectures (ResNet, DenseNet)
- Implement learning rate scheduling
- Try different optimizers (SGD with momentum, RMSprop)
- Add batch normalization layers
- Ensemble multiple models for higher accuracy

## License

This project is open source and available for educational purposes.

## Acknowledgments

- MNIST dataset: Yann LeCun, Corinna Cortes, and Christopher J.C. Burges
- TensorFlow/Keras framework