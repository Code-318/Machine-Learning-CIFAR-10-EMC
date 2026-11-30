# CIFAR-10 Image Classification CNN EMC Machine Learning

## Project Overview

This project implements a Convolutional Neural Network (CNN) using TensorFlow and Keras to classify images from the CIFAR-10 dataset.

CIFAR-10 contains 60,000 colour images, each measuring 32 × 32 pixels, divided into 10 different classes.

The objective is to train a neural network that can identify the object represented in an image.

The project uses a custom residual CNN architecture, includes convolutional layers, batch normalisation, residual connections and dropout to improve learning and generalisation.

## Required Dependencies

The project is written in Python and uses the following libraries:

- **TensorFlow / Keras** – Neural Network construction and training.
- **NumPy** – Numerical operations and data manipulation.
- **Matplotlib** – Visualisation of training results.

We show how to install the required dependancies i
## Dataset

The model uses the CIFAR-10 dataset, which contains 60,000 labelled images across 10 classes:

- Aeroplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

The dataset is divided into three subsets:

| Subset | Number of images | Reason |
|---:|:---:|:---:|
| Training | 45,000 | To train with |
| Validation | 5,000 | Test each Epoch |
| Testing | 10,000 | Final test |

Pixel values are normalised to the range 0–1 by dividing by 255 to allow for smooth steady adjustments in weight.

Data augmentation is applied during training using random horizontal and vertical flips, translations and rotations. This introduces variation/augmentation into the training images and reduces overfitting. (where the model memorises exact pixel values rather than patterns.)

## Training Configuration

The model is trained using the following configuration:

| Parameter | Value |
|---|---:|
| Epochs | 60 |
| Batch size | 64 |
| Optimiser | Adam |
| Initial learning rate | 0.00003 |
| Maximum learning rate | 0.001 |
| Weight decay | 0.0003 |
| Learning rate schedule | Warmup followed by cosine decay |
| Loss function | Sparse Categorical Crossentropy |

A learning rate warmup is used during the first three epochs, gradually increasing the learning rate from 0.00003 to 0.001.

After warmup, cosine decay gradually reduces the learning rate over the remaining training epochs.

## Performance

The dataset's validation subset is used to monitor model performance during training.

After training, the model is evaluated against the separate test dataset.

The main evaluation metrics are:

- **Accuracy** – the proportion of images classified correctly.
- **Loss** – a measure of the difference between the predicted class probabilities and the correct labels.

Training and validation accuracy and loss are also plotted to help assess learning performance and identify potential overfitting.

### Results

| Metric | Result |
|---|---|
| Final training accuracy | 0.98 |
| Final validation accuracy | 0.93 |
| Test accuracy | 0.89 |
| Test loss | 0.25 |

## Saving the Model

After training, the model is saved in Keras format:

```python
model.save("my_cnn.keras")
```

This allows the trained model to be loaded later without having to repeat the training process.

We run the project using CNN.py

## Running the Project

### Training the AI
1. Open Google Collab or your chosen IDE
2. If using collab, use our Train.ipynb File, Otherwise use our Train.py file.
3. Run the code 
4. Wait for training and evaluation to complete.
5. View the generated accuracy and loss graphs and the final test results.

(If you don't have a good GPU, we recommend you use google Colab, and run our Train.ipynb file. This way you can re-run the cell 2 without having to re import the Cifar 10 database which is dealt with in cell 1)

### Running our CNN image detection
### 1. Clone the repository
```bash
git clone https://github.com/Code-318/Machine-Learning-CIFAR-10-EMC.git
cd Machine-Learning-CIFAR-10-EMC
```

### 2. Create a virtual environment (Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the GUI
Because the folder name contains a space, keep the quotes around the file path:
```bash
python "src/CNN classifier/main.py"
```
