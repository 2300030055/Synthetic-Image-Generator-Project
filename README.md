**Project Title**
Dataset Balancing in Fashion Images using Vanilla Generative Adversarial Network

**Project Objective**
To solve the problem of class imbalance in fashion image datasets by generating realistic synthetic images using a Vanilla GAN so that machine learning models can learn fairly and accurately across all categories.

**Problem Statement**
Many fashion datasets contain unequal numbers of images for different clothing categories. Models trained on such data become biased toward majority classes and fail to perform well on minority categories. Manual data collection is costly and slow, and traditional oversampling often causes overfitting.

**Why This Project**
This project focuses on solving a real world data quality problem using a simple and effective deep learning approach. It demonstrates how synthetic data generation can reduce bias, improve model generalization and support scalable dataset expansion without heavy manual effort.

**Dataset Used**
Fashion image dataset consisting of grayscale images with fixed dimensions. Images represent different clothing categories and are suitable for training image generation models.

**Data Preprocessing**
Images are converted into tensors for neural network processing. Pixel values are normalized to maintain consistent numerical range. Data is organized into shuffled mini batches to improve learning stability. Class labels are preserved only for analysis while the training remains unsupervised.

**Model Architecture**
The generator converts random noise into structured images through multiple dense layers. Non linear activation functions maintain gradient flow and batch normalization stabilizes learning. The final layer reshapes numerical output into image format.
The discriminator analyzes images and predicts whether they are real or synthetic. It learns meaningful image features to improve classification accuracy.

**Training Methodology**
The discriminator is trained using real and generated images. The generator learns to produce images that appear realistic enough to fool the discriminator. Binary cross entropy loss and adaptive optimization techniques are applied. Training continues over multiple epochs with continuous monitoring of performance.

**Evaluation Strategy**
Generated images are visually analyzed to measure clarity, realism and diversity. Patterns such as blur, repetition or noise indicate training issues. Visual inspection ensures that synthetic images are suitable for dataset augmentation.

**Deployment Approach**
The trained generator model is saved and reused without retraining. It can be integrated into simple applications or web interfaces for real time image generation and experimentation.

**Monitoring and Stability**
Training balance between generator and discriminator is continuously observed. Proper balance prevents model collapse and ensures consistent improvement in image quality.

**Applications**
Useful for balancing datasets in machine learning projects. Supports privacy friendly data generation. Helps improve fairness and accuracy in retail and vision based AI systems.

**Conclusion**
This project shows how a Vanilla GAN can effectively reduce dataset imbalance by generating synthetic fashion images. The solution is scalable, efficient and practical for real world machine learning applications.
