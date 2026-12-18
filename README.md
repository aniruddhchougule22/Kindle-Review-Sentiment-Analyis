# Kindle Review Sentiment Analysis

A Natural Language Processing (NLP) and machine learning project that analyzes written Kindle product reviews and predicts a binary sentiment label from the review rating. The project preprocesses review text, converts it into numerical features using Bag of Words (BoW) and TF-IDF, and trains Gaussian Naive Bayes classifiers to compare the two text-representation approaches.

# Project Overview
Online customer reviews provide useful feedback about products and reading experiences. This project uses the reviewText and rating columns from the all_kindle_review.csv dataset to prepare review text for machine learning and classify each review based on its rating.

Note: The code groups every rating of 3 or above into class 1. Therefore, this is a rating-based binary classification task; class 1 should not automatically be interpreted as strictly positive because a rating of 3 may be neutral.

# Objectives

- Load and inspect Kindle customer review data.
- Check missing values and examine rating distribution.
- Convert numerical ratings into binary target labels.
- Clean review text using common NLP preprocessing techniques.
- Transform text into numerical features using BoW and TF-IDF.
- Train Gaussian Naive Bayes models on both feature representations.
- Evaluate predictions using accuracy and confusion matrices.

# Technologies and Libraries
- Python – core programming language
- Pandas – dataset loading and manipulation
- Regular Expressions (re) – text cleaning
- NLTK – English stopwords and WordNet lemmatizer tools
- BeautifulSoup – removal of HTML markup
- Scikit-learn – train/test split, vectorization, model training, and evaluation
- Jupyter Notebook – interactive development environment
# Project Workflow

1. Load the dataset: Read all_kindle_review.csv with Pandas and select the reviewText and rating columns.
2. Inspect the data: Check dataset shape, missing values, unique ratings, and rating counts.
3. Create target labels: Map ratings below 3 to 0 and ratings of 3 or above to 1.
4. Preprocess the reviews: Convert text to lowercase, remove unwanted characters, English stopwords, URLs, HTML tags, and extra whitespace.
5. Split the data: Divide the review text and labels into training and testing sets using an 80:20 split.
6. Vectorize the text: Create separate BoW and TF-IDF feature matrices. Fit each vectorizer on the training text and use it to transform the test text.
7. Train the models: Fit a Gaussian Naive Bayes classifier for the BoW features and another for the TF-IDF features.
8. Evaluate the models: Generate predictions, confusion matrices, and accuracy scores to assess performance.

# Dataset Requirements
Place the dataset file in the project directory:
all_kindle_review.csv
The CSV file must contain these columns:
Column	Description
reviewText	Written customer review
rating	Numerical review rating used to create the target label
The dataset itself is not included in this repository. Add it locally before running the notebook, subject to the dataset's applicable terms of use.

# Installation
1. Clone or download this repository.
2. Open a terminal in the project directory.
3. Install the required packages:
pip install pandas numpy nltk beautifulsoup4 lxml scikit-learn jupyter
4. Launch Jupyter Notebook:
jupyter notebook
5. Open the project notebook and run the cells in order. Make sure all_kindle_review.csv is in the expected directory.
NLTK stopwords are downloaded in the notebook. If you decide to apply WordNet lemmatization, download the required WordNet resources as well.

# Model Evaluation
The notebook evaluates the models using:
- Confusion matrix: Shows the counts of correct and incorrect predictions for each class.
- Accuracy score: Measures the proportion of correct predictions.
The code imports classification_report, but does not currently print it. You can add it to inspect precision, recall, and F1-score for each class.
Important Code Correction
In the supplied code, the TF-IDF prediction line calls the BoW model by mistake:
y_pred_tfidf = nb_model_bow.predict(X_test_tfidf)  # Incorrect model
Use the TF-IDF-trained model instead:
y_pred_tfidf = nb_model_tfidf.predict(X_test_tfidf)
Then calculate the TF-IDF confusion matrix and accuracy from y_pred_tfidf. The BoW and TF-IDF models must each predict using the feature representation on which they were trained.

# Current Implementation Notes
- A WordNetLemmatizer object is created, but the supplied code does not yet apply lemmatization to the review text.
- The train/test split does not specify random_state or stratify, so results may vary between runs and class proportions may differ slightly between splits.
- The vectorized matrices are converted to dense NumPy arrays with .toarray(). This can use substantial memory for a large text dataset.
- The code selects reviewText and rating; rows with missing values in these fields should be handled before text preprocessing and model training.

# Possible Future Enhancements
- Apply WordNet lemmatization as part of the preprocessing pipeline.
- Handle missing or empty review text and validate rating values.
- Use a reproducible, stratified train/test split.
- Compare additional classifiers such as Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Classification.
- Report precision, recall, F1-score, and cross-validation results.
- Use sparse feature matrices where supported to reduce memory usage.
- Build a simple interface that accepts a new review and displays its predicted class.

# Learning Outcomes
This project provides practical experience with text preprocessing, rating-based label creation, BoW and TF-IDF feature extraction, Naive Bayes classification, and model evaluation using Scikit-learn.
# Author
Aniruddh Chougule
