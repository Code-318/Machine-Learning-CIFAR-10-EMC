# CIFAR-10 Image Classification CNN Report

## Introduction

This project aims to create a convolutional neural network (CNN) which is capable of categorising images by content from the CIFAR-10 dataset. There are 10 categories, containing images of objects such as modes of transport and animals. By processing the images through the layers of the neural network, the model is able to calculate a set of weights, representing how likely an image from CIFAR-10 is to be any of the 10 categories.

We were given this task by 

// DO RESULTS FOR DIFFERENT OPTIMISERS AND ACTIVATION FUNCTIONS
// DO RESULTS THAT SHOWCASE EACH OF THE OPTIMISATIONS/PROBLEMS (UNDER/OVERFITTING)
// Make some challenges and omprovements

## Fundamentals
Before we dive into our model, it is important to understand the fundamental principles of how neural networks operate and learn. If you are already confident in your knowledge on neural networks, feel free to skip this section.

### 1. Neurons
A neuron is a fundamental computational unit within a neural network. It receives input/s, performs an operation and returns an output.

Each input is multiplied by a given weight, with a bias added to the result. The weighted inputs are then passed through an activation function. Mathematically, a neuron can be represented as:

$z = \sum_{i=1}^{n} w_i x_i + b$

$a = f(z)$

- $x_i$ represents an input value.
- $w_i$ represents the weight associated with that input.
- $b$ represents the bias.
- $f$ represents the activation function.
- $a$ represents the neuron's output.
- $z$ represents the output of the neuron before the activation function

### 2. Weights and Biases
Weights and biases are the trainable parameters of a neural network. They are adjusted during training to improve the network's predictions.

**Weights** determine the influence that individual inputs have on a neuron's output. A larger positive weight increases an input's contribution, and a negative weight decreases it.

**Biases** provide an additional adjustable value that shifts the neuron's output independently of its inputs.

Initially, weights are assigned values using a weight initialisation method. During training, these parameters are repeatedly updated through optimisation.<br>
The ultimate aim is to find parameter values that minimise the network's loss function.

### 3. Activation Functions

Activation functions transform the output of a neuron before it is passed to the next layers.<br>
Their purpose is to introduce non-linearity into the network. Without non-linear activation functions, a network consisting of multiple linear layers would behave like a single linear transformation, limiting the complexity of patterns the network could learn.

One commonly used activation function is the Rectified Linear Unit (ReLU):

$f(x)=\max(0,x)$

ReLU outputs zero for negative inputs and returns the original value for positive inputs.

It is widely used in CNNs despite its simplicity, because it is computationally not expensive and helps reduce the vanishing gradient problem associated with activation functions such as sigmoid.

### 4. Forward Propagation

Forward propagation is the process through which input data travels through a neural network to produce a prediction.

In an image classification task, the network receives an image as its input. Each layer processes the information and passes its output to the next layer until the final classification layer produces a set of predictions.

For our project, the input consists of a 32 × 32 RGB image, which is processed by successive convolutional and residual layers before producing ten output values corresponding to the CIFAR-10 classes.

### 5. Loss Functions

A loss function measures how different a model's predictions are from the correct target values.
The objective of training is to minimise this loss, allowing the network to produce accurate predictions.
<br>For this project, we used Sparse Categorical Crossentropy:

$L=-\log(p_{\text{correct}})$

Where $p_{\text{correct}}$ represents the predicted probability assigned to the correct class.

A high loss indicates that the model has assigned a relatively low probability to the target, whereas a low loss indicates that the prediction assigned high probability to the target.

### 6. Gradients

A gradient measures how much a function changes with respect to a particular variable.
In neural networks, gradients describe how the loss changes when individual weights are adjusted.
For a weight (w), its gradient is represented by:

$\frac{\partial L}{\partial w}$

This derivative indicates both the direction and rate at which the loss changes with respect to said weight.

A positive gradient indicates that increasing the weight increases the loss.<br>
A negative gradient indicates that increasing the weight decreases the loss.<br>
A gradient close to zero indicates that small changes to the weight have little effect on the loss.

Gradients are important because they provide the information required to determine how the network's weights should be adjusted during training.

### 7. Backpropagation

Backpropagation is the algorithm used to calculate gradients throughout a neural network.

After forward propagation produces a prediction, the loss function calculates the prediction error.<br>Backpropagation then works backwards through the network, applying the chain rule to calculate how the loss was effected by each trainable parameter.

The chain rule allows gradients to be calculated across multiple interconnected operations by multiplying their individual derivatives.<br>
This is particularly important in deep neural networks, where gradients must travel through many layers.

The resulting gradients are passed to an optimiser in our case Adam, which uses them to update the network's parameters.

### 8. Optimisation

Optimisation is the process of adjusting a neural network's trainable parameters to minimise its loss function. <br>
One fundamental optimisation algorithm is gradient descent. It updates weights in the opposite direction to their gradients:

$w_{\text{new}}=w_{\text{old}}-\alpha\frac{\partial L}{\partial w}$

Where:

- $w_{\text{new}}$ is the updated weight.
- $w_{\text{old}}$ is the previous weight.
- $\alpha$ is the learning rate.
- $\frac{\partial L}{\partial w}$ is the gradient.

The learning rate controls the size of each update. If it is too small, training may progress slowly. If it is too large, updates may overshoot useful parameter values, causing unstable training.

More advanced optimisers, such as Adam, improve upon basic gradient descent by adapting updates using information from previous gradients.

### 9. Epochs and Batches

Training data is generally processed in smaller groups called batches rather than being passed through the entire network simultaneously.
<br>
A batch is a subset of the training dataset processed together during a training step. After processing a batch, the optimiser updates the model's weights.

An epoch represents one complete pass through the entire training dataset.
<br>
For example, this project uses:

45,000 training images.
<br>
A batch size of 64.
<br>
60 training epochs.

This means the model processes the training dataset in approximately 704 batches per epoch, resulting in approximately 42,240 weight-update steps across 60 epochs.

Repeatedly exposing the network to the training dataset allows it to gradually adjust its parameters and improve its predictions.

### 10. The Complete Training Process

The concepts described above compile to form the neural network training cycle:

- Input: A batch of training images and their corresponding labels are supplied to the network.
- Forward propagation: The network processes the images and generates predictions.
- Loss calculation: The loss function measures the difference between the predictions and the correct labels.
- Backpropagation: Gradients are calculated using the chain rule.
- Optimisation: The optimiser uses these gradients to update the network's weights.
- Iteration: The process repeats for subsequent batches until an epoch is completed.

This cycle is repeated over multiple epochs, allowing the network to learn increasingly useful representations of the training data.

## Dataset

Our model uses the CIFAR-10 dataset, which contains 60,000 labelled images across 10 classes:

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

## Model Architecture
### 1. Overview
The model uses a Convolutional Neural Network with residual blocks. It takes a $32 \times 32 \times 3$ RGB image as input and processes it, producing ten classification outputs.

The architecture consists of six residual blocks, organised into three convolutional stages. Each stage progressively increases the number of feature channels while reducing the spatial dimensions of the feature maps.

Following the convolutional stages, Global Average Pooling is applied to reduce the extracted features into a one-dimensional vector. This is passed through a final Dense layer containing ten output units, producing a logit for each classification category.

The architecture also incorporates data augmentation, Batch Normalisation and Dropout to improve training stability and generalisation.

### 2. Input Dimensions and Feature Channels

The network accepts input images with dimensions of 32 × 32 × 3, representing the height, width and three RGB colour channels respectively.

The first convolutional stage increases the number of channels from 3 to 64. These additional channels represent feature maps generated by individual convolutional filter.

Each filter learns to respond to particular patterns within the input, such as edges, textures and colour transitions. By using multiple filters, the network can extract lots of features at the same time.

As the network progresses through its convolutional stages, the number of channels increases from 64 to 128 and then 256. This provides the network with a greater number of feature representations, allowing it to learn increasingly complex patterns.

Unlike the original RGB channels, these feature channels do not directly represent colours. Instead, they contain numerical activations describing the features detected by the network.

### 3. Data Augmentation and Regularisation

Data augmentation was used to increase the variety of training examples. Augmentation generates variations of training images, helping the network generalise to images it hasn't encountered before.

Keras augmentation layers are active during training but do not randomly transform images during inference.

Augmentation helps to prevent overfitting, the process in which the CNN memorises specific pixel values rather than trends and patterns. Overfitting results in the training accuracy increasing drastically and the validation/testing accuracy both declining.

The model applies 3 augmentations each epoch:
- Random horizontal and vertical flipping.
- Random translation.
- Random rotation.

Dropout was also used, with rates increasing from 0.1 to 0.3 across the network. This is a regularisation technique that randomly turns off a fraction of neurons or feature maps during training.

We also used some weight decay to help reduce overfitting. This slightly reduces all of the weights every training step to prevent the weights from hyperfixating on useless training noise.

### 4. Residual Blocks
The CNN uses six residual blocks, with two in each convolutional stage. Each block contains two convolutional layers, followed by Batch Normalisation. ReLU activation is applied after the first convolution and again after the shortcut connection is added.

The main feature of a residual block is its shortcut connection, which allows the original input to bypass the convolutional layers and be added to their output.

Rather than forcing a block to learn an entirely new representation, a residual block can learn a change to its input and add that change back to the original input.
This is called a residual connection.

Shortcut connections help reduce the vanishing gradient problem by providing a more direct route for gradients to flow backwards during training.
<br>
If the input and output have different numbers of channels, a 1 × 1 convolution adjusts the shortcut's dimensions so that the two outputs can be added together.

### 5. 
## References

[1] Goodfellow, I., Bengio, Y. and Courville, A.
Deep Learning. MIT Press, 2016.
https://www.deeplearningbook.org/

[2] Zhang, A. et al.
Dive into Deep Learning.
https://d2l.ai/

[3] TensorFlow.
Keras documentation.
https://www.tensorflow.org/guide/keras

[4] Stanford University.
CS231n: Convolutional Neural Networks for Visual Recognition.
https://cs231n.stanford.edu/
