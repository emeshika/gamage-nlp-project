# Deep Learning for Recruitment Data: Resume Classification Pipeline 🤖📄

## Project Overview
This project applies deep learning and advanced Natural Language Processing (NLP) techniques to automate candidate screening workflows. By building an artificial neural network from scratch, the system ingests raw text from unstructured resumes (`Resume_str`), extracts meaningful professional keyword distributions, and accurately classifies them into targeted job categories.

The ultimate objective is to replace manual resume indexing with high-fidelity automated text classification, allowing talent acquisition teams to scan and bucket thousands of CVs efficiently based on structural pattern recognition.

## Key Features
* **NLP Text Standardization Pipeline:** Implements programmatic lowercase conversions, punctuation/noise purging, and NLTK-based professional stop word filtration to maximize word convergence speed.
* **Sequence Tokenization:** Transforms unstructured candidate statements into uniform numerical sequences utilizing the Keras Tokenizer layer with a maximum sequence limit of 200 tokens.
* **Deep Neural Network Architecture:** Features a multi-layered Feedforward Network (Multi-Layer Perceptron - MLP) layout optimized for text token pattern tracking.
* **Multi-Class Optimization:** Employs Softmax activation coupled with Categorical Crossentropy loss modeling to scale classification predictions cleanly across multiple distinct industry sectors.

## Neural Network Model Architecture
The network is built sequentially using the Keras API framework:
1. **Input Layer (Embedding):** Maps input sequences dynamically based on total vocabulary size.
2. **Hidden Layers (Dense):** Fully connected structural layers leveraging Rectified Linear Unit (ReLU) activation functions to identify deep feature clusters.
3. **Output Layer (Softmax):** Computes final non-linear probability spreads across targets for clean job category matching.

## Tech Stack
* **Language:** Python 3.x
* **Deep Learning Framework:** Keras, TensorFlow
* **Natural Language Processing:** NLTK, Tokenizer APIs
* **Data Engineering & Visualization:** Pandas, NumPy, Matplotlib

## Key Performance Insights
* **High-Accuracy Convergence:** The model achieved an outstanding training accuracy profile of approximately **97%**.
* **Robust Pattern Recognition:** Monitored training and validation paths mapped a steady, concurrent loss drop, proving stable keyword-cluster pairing (e.g., matching "Python" and "Machine Learning" tokens strictly to Data Science roles) without signs of extreme overfitting.
