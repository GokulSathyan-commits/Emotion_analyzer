# Emotion Analyzer Using Machine Learning

## Overview
This project implements an emotion detection system using machine learning techniques in Python. It processes text data, extracts features using TF-IDF vectorization, and classifies text into six emotions.

## Key Components

### Text Cleaning (`clean_text` function)
- Converts input text to lowercase.
- Removes punctuation and numbers, replacing them with spaces.
- Eliminates extra spaces for consistent input formatting.

### Data Loading and Preparation (`emotion_analysis` function)
- Loads the dataset CSV file with text and emotion labels.
- Validates the expected number of columns and drops null rows.
- Maps numeric emotion labels to meaningful emotion names.
- Splits data into training and testing sets with stratification to preserve distribution.

### Feature Extraction (TF-IDF)
- Vectorizes text data using TF-IDF with unigrams and bigrams.
- Limits features to the top 2000, removes stopwords, and ignores rare terms.

### Model Training and Evaluation
- Trains Naive Bayes and Logistic Regression models on the training data.
- Evaluates model accuracy on the test set.
- Selects the best performing model and reports detailed accuracy.
- Displays a confusion matrix for performance analysis across emotions.

### New Text Emotion Prediction (`predict_emotion` function)
- Takes new input text and applies cleaning and vectorization.
- Predicts the emotion label and outputs prediction confidence.
- Displays probabilities for all emotion categories for better interpretability.

## Usage
Run the script to train and evaluate models. Use the returned `predict_emotion` function to classify new sentences interactively.

## Dependencies
- pandas
- scikit-learn
