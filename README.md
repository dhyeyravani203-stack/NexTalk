# NexTalk – Customer Support Intelligence

> An NLP-based customer query classification and intelligent ticket-routing system built for academic evaluation.

**Enrollment Numbers:** 23SE02ML235 · 23SE02ML252  
**Degree:** B.Tech – Artificial Intelligence & Machine Learning  
**Domain:** Natural Language Processing and Machine Learning

---

## Table of Contents

1. [Project Introduction](#1-project-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Proposed Solution](#4-proposed-solution)
5. [Existing System Limitations](#5-existing-system-limitations)
6. [Proposed System Advantages](#6-proposed-system-advantages)
7. [Technologies Used](#7-technologies-used)
8. [System Requirements](#8-system-requirements)
9. [Project Architecture](#9-project-architecture)
10. [Dataset Creation and Structure](#10-dataset-creation-and-structure)
11. [Data Loading and Preparation](#11-data-loading-and-preparation)
12. [TF-IDF Explanation](#12-tf-idf-explanation)
13. [Logistic Regression Explanation](#13-logistic-regression-explanation)
14. [Training and Testing Methodology](#14-training-and-testing-methodology)
15. [Evaluation Metrics](#15-evaluation-metrics)
16. [Model Serialisation](#16-model-serialisation)
17. [Confidence-Based Routing](#17-confidence-based-routing)
18. [Application Modules](#18-application-modules)
19. [How to Install Dependencies](#19-how-to-install-dependencies)
20. [How to Generate the Dataset](#20-how-to-generate-the-dataset)
21. [How to Train the Model](#21-how-to-train-the-model)
22. [How to Evaluate the Model](#22-how-to-evaluate-the-model)
23. [How to Run the Application](#23-how-to-run-the-application)
24. [Sample Input/Output](#24-sample-inputoutput)
25. [Limitations](#25-limitations)
26. [Future Scope](#26-future-scope)
27. [How to Demonstrate to a Mentor](#27-how-to-demonstrate-to-a-mentor)

---

## 1. Project Introduction

NexTalk is a locally trained, fully offline NLP application that reads a customer support message, determines what kind of issue the customer is describing, and decides which support department should handle it.

It demonstrates a complete machine learning pipeline: from raw dataset creation through preprocessing, TF-IDF vectorisation, Logistic Regression training, model evaluation, serialisation, and a Streamlit web dashboard — all without using any external AI API, pretrained model, or internet connection at runtime.

---

## 2. Problem Statement

Customer support teams receive large volumes of incoming messages every day. Manually reading and directing each message to the right department is slow, error-prone, and expensive. An automated system that can read the message, understand what the customer needs, and route the ticket to the correct team saves time and improves response quality.

---

## 3. Objectives

- Build a labeled dataset of customer support messages covering eight real-world categories.
- Train a Logistic Regression classifier using TF-IDF features derived from that dataset.
- Evaluate the trained model on data it has never seen before.
- Implement confidence-based ticket routing using the model's prediction probabilities.
- Deliver a usable Streamlit dashboard for demonstration and testing.

---

## 4. Proposed Solution

The system follows four sequential pipeline stages:

1. **Data Preparation** – Load and clean a CSV dataset; apply text normalisation; split 80/20 for training and testing.
2. **TF-IDF Vectorisation** – Convert each message into a numerical vector representing word importance.
3. **Logistic Regression Training** – Learn a linear decision boundary for each of the eight categories.
4. **Serialisation and Routing** – Save the model and vectorizer; load them at runtime; route tickets by confidence.

---

## 5. Existing System Limitations

Traditional rule-based support systems:
- Require manually written keyword lists that must be maintained.
- Cannot handle synonyms, paraphrasing, or new vocabulary.
- Do not assign a confidence level to their decision.
- Cannot learn from patterns in historical data.

---

## 6. Proposed System Advantages

- Learns patterns from labeled examples rather than hand-written rules.
- Handles natural language variation, synonyms, and paraphrasing within the vocabulary seen during training.
- Produces a numeric confidence score for each prediction.
- Automatically routes high-confidence tickets and flags uncertain ones for human review.
- Runs entirely offline after installation.
- Explainable: every component (preprocessing, TF-IDF, Logistic Regression) can be understood and described mathematically.

---

## 7. Technologies Used

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.12.10 | Primary programming language |
| Pandas | 2.2.3 | Dataset loading and manipulation |
| NumPy | 1.26.4 | Numerical operations |
| Scikit-learn | 1.5.2 | TF-IDF vectoriser, Logistic Regression, evaluation |
| Joblib | 1.4.2 | Model serialisation |
| Matplotlib | 3.9.4 | Visualisation |
| Seaborn | 0.13.2 | Confusion matrix heat-map |
| Streamlit | 1.41.1 | Interactive web dashboard |
| NLTK | 3.9.1 | (Available for optional advanced preprocessing) |

---

## 8. System Requirements

- **OS:** Windows, macOS, or Linux
- **Python:** 3.12.x
- **RAM:** ≥ 4 GB
- **Disk:** ≥ 500 MB
- **Internet:** Required only for initial `pip install`. All runtime operations are offline.

---

## 9. Project Architecture

```
Raw customer message
       │
       ▼
  Preprocessing (src/preprocess.py)
  - Lowercase
  - Remove URLs
  - Keep letters, digits, apostrophes
  - Collapse whitespace
  - Preserve negation words
       │
       ▼
  TF-IDF Vectorisation (sklearn TfidfVectorizer)
  - Unigrams + bigrams
  - Up to 15,000 features
  - Sublinear TF scaling
  - Fitted only on training data
       │
       ▼
  Logistic Regression (sklearn LogisticRegression)
  - 8 output classes
  - Balanced class weighting
  - lbfgs solver
  - Probability estimation enabled
       │
       ▼
  Confidence Routing (src/routing.py)
  - Confidence >= 0.65 → Auto-route to department
  - Confidence < 0.65  → Manual review
  - Invalid / empty    → Rejected immediately
       │
       ▼
  Routing Result
  - Category, department, confidence, status, reason
```

---

## 10. Dataset Creation and Structure

**File:** `dataset/customer_support.csv`

**Columns:**
| Column | Type | Description |
|---|---|---|
| text | str | Customer support message |
| category | str | One of the 8 supported categories |

**Statistics:**
- Total records: **1,987 unique messages**
- Categories: **8**
- Approximate balance: each category has 236–285 examples

**Categories:**
| Category | Department |
|---|---|
| ORDER_STATUS | Order Management |
| DELIVERY_ISSUE | Delivery Support |
| REFUND_REQUEST | Refund Department |
| PAYMENT_ISSUE | Payment Support |
| ORDER_CANCELLATION | Order Management |
| PRODUCT_ISSUE | Product Support |
| ACCOUNT_ISSUE | Account Support |
| GENERAL_INQUIRY | General Customer Support |

The dataset was generated by `src/generate_dataset.py` and stored locally. It includes short questions, long complaints, requests, statements, and conversational variations. No category name appears literally in any message.

---

## 11. Data Loading and Preparation

**File:** `src/preprocess.py`

Steps applied to every message:

1. **Load CSV** – using Pandas; validate that `text` and `category` columns exist.
2. **Drop missing** – rows with empty text or category are removed.
3. **Remove duplicates** – exact duplicate messages are dropped.
4. **Lowercase** – all characters converted to lowercase.
5. **Remove URLs** – http and www patterns stripped.
6. **Keep useful characters** – letters, digits, apostrophes, and spaces. All other characters removed.
7. **Collapse whitespace** – multiple spaces reduced to one.
8. **Validate categories** – rows whose category is not in the supported eight are dropped.
9. **Drop short results** – messages shorter than 3 characters after cleaning are dropped.
10. **Train/test split** – stratified 80/20 split with `random_state=42`.

**Key design decision:** Negation words (`not`, `never`, `no`) are **not** removed. In customer support, "my product is not working" and "my product is working" have opposite meanings. Removing negation would cause the classifier to confuse them.

---

## 12. TF-IDF Explanation

TF-IDF stands for **Term Frequency–Inverse Document Frequency**. It converts a text message into a vector of numbers, where each number represents how important a word is in that message.

**Term Frequency (TF):**
```
TF(word, message) = count of word in message / total words in message
```
With sublinear scaling (used in this project):
```
TF = 1 + log(raw_count)   if raw_count > 0, else 0
```

**Inverse Document Frequency (IDF):**
```
IDF(word) = log(1 + N / (1 + df))
```
where N is the total number of messages and df is the number of messages containing the word. Words that appear in almost every message (like "the", "is") get a low IDF value and therefore contribute little to classification.

**TF-IDF = TF × IDF**

A word that appears often in one message but rarely across all messages gets a high TF-IDF score, making it a strong signal for that message's category.

**Bigrams:** We also include two-word combinations (e.g., `"my order"`, `"cancel order"`), which help the classifier understand common phrases in customer messages.

**Data leakage prevention:** The vectorizer is **fitted only on training data**. The test set is transformed using the vocabulary learned from training, never the other way around. Fitting on the full dataset before splitting would artificially inflate evaluation scores.

---

## 13. Logistic Regression Explanation

Logistic Regression is a supervised classification algorithm. Despite the name, it is used for classification, not regression.

**How it works for multi-class classification:**

The model learns a weight vector **w_k** for each class k (we have 8 classes). For a new message represented as a TF-IDF vector **x**, the probability of class k is:

```
P(y=k | x) = exp(w_k · x + b_k) / Σ exp(w_j · x + b_j)
```

This is called the **softmax** function. It converts raw scores into probabilities that sum to 1 across all eight classes.

During training, the model minimises the **cross-entropy loss** using the L-BFGS optimisation algorithm, adjusting all weight vectors simultaneously until the predictions on the training set are as accurate as possible.

**Why Logistic Regression is appropriate here:**
- It is fast to train even with thousands of features.
- It is interpretable: the weight of each word-feature shows how much it contributes to each category.
- It outputs calibrated class probabilities, which we use for confidence-based routing.
- It generalises well to text classification with TF-IDF features.

**Regularisation:** The parameter `C=5.0` controls regularisation. A higher C means weaker regularisation (the model fits more closely to training data). We use balanced class weighting to prevent bias toward more frequent categories.

---

## 14. Training and Testing Methodology

1. The dataset is split **once** with stratification: 80% training (1,589 examples) and 20% testing (398 examples).
2. The TF-IDF vectorizer is **fitted on training data only**.
3. The Logistic Regression model is **trained on vectorised training data only**.
4. Evaluation is performed on the **held-out test set**, which the model has never seen.
5. This ensures the reported metrics reflect true generalisation performance, not memorisation.

**Random seed:** `random_state=42` is used throughout for reproducibility. Running the pipeline multiple times always produces the same split and results.

---

## 15. Evaluation Metrics

**Accuracy:**  
Proportion of test messages classified correctly.  
`Accuracy = correct predictions / total predictions`

**Precision (weighted):**  
For each class, precision = TP / (TP + FP). Weighted precision averages this across classes proportionally to their support (number of test examples).

**Recall (weighted):**  
For each class, recall = TP / (TP + FN). Weighted recall averages this across classes proportionally to their support.

**F1-Score (weighted):**  
Harmonic mean of precision and recall. Weighted F1 = 2 × (P × R) / (P + R), averaged across classes.

**Confusion Matrix:**  
An 8×8 grid where each cell (i,j) shows how many examples of true class i were predicted as class j. Perfect classification fills only the diagonal.

**Actual results on this model:**

| Metric | Value |
|---|---|
| Accuracy | 92.46% |
| Weighted Precision | 92.67% |
| Weighted Recall | 92.46% |
| Weighted F1-Score | 92.48% |

---

## 16. Model Serialisation

After training, the classifier and vectorizer are saved as binary files using **Joblib**, which is the recommended serialisation library for scikit-learn objects.

```
models/
├── classifier.pkl       – trained LogisticRegression object
└── tfidf_vectorizer.pkl – fitted TfidfVectorizer object
```

At prediction time, both files are loaded from disk once per process and cached in memory. The application never re-trains the model; it only loads the saved artefacts.

**Why Joblib instead of pickle?**  
Joblib uses memory mapping for large NumPy arrays, making it faster and more memory-efficient than the standard `pickle` module for scikit-learn models.

---

## 17. Confidence-Based Routing

After predicting class probabilities with `clf.predict_proba()`, the system takes the **maximum probability** as the confidence score.

```
confidence = max(P(y=1|x), P(y=2|x), ..., P(y=8|x))
```

**Routing decision:**

| Confidence | Action | Description |
|---|---|---|
| ≥ 65% | Auto-Route | Ticket assigned to predicted department |
| < 65% | Manual Review | Ticket sent to human support agent |
| Invalid input | Rejected | Empty, too short, or unrecognised vocabulary |

**Important note:** This confidence score is the model's internal probability estimate. It reflects how clearly the input message resembles the training examples for the predicted class. It is not a formally calibrated probability in the strict statistical sense. The application displays it as "Prediction Confidence" and explains this limitation.

**Input validation checks (before the ML model is consulted):**
- Empty or whitespace-only messages → rejected immediately.
- Messages with fewer than 2 meaningful tokens → rejected.
- Messages whose TF-IDF vector is entirely zero (no vocabulary match) → rejected.

---

## 18. Application Modules

| File | Responsibility |
|---|---|
| `src/config.py` | All constants: paths, categories, hyperparameters, thresholds |
| `src/generate_dataset.py` | Generates `dataset/customer_support.csv` |
| `src/preprocess.py` | Text cleaning, normalisation, train/test splitting |
| `src/train.py` | TF-IDF fitting, model training, serialisation |
| `src/evaluate.py` | Loads saved model, evaluates on test set, writes reports |
| `src/predict.py` | Loads artefacts, single-message prediction |
| `src/routing.py` | Applies confidence threshold and routing logic |
| `app.py` | Streamlit dashboard (5 pages) |
| `tests/test_pipeline.py` | 43 automated tests covering all pipeline components |

---

## 19. How to Install Dependencies

```bash
# From the project root directory
pip install -r requirements.txt
```

All packages install locally. No internet connection is required after this step.

---

## 20. How to Generate the Dataset

```bash
python -m src.generate_dataset
```

This creates `dataset/customer_support.csv` with 1,987 labeled messages. It is safe to run multiple times; the output is deterministic.

---

## 21. How to Train the Model

```bash
python -m src.train
```

This:
1. Loads and preprocesses the dataset.
2. Fits the TF-IDF vectorizer on training data.
3. Trains Logistic Regression.
4. Saves `models/classifier.pkl` and `models/tfidf_vectorizer.pkl`.
5. Writes `reports/training_summary.txt` and partially fills `reports/model_metrics.json`.

---

## 22. How to Evaluate the Model

```bash
python -m src.evaluate
```

This:
1. Loads the saved model artefacts.
2. Runs inference on the held-out test set.
3. Prints accuracy, precision, recall, and F1 to the console.
4. Saves `reports/classification_report.txt`.
5. Saves `reports/confusion_matrix.png`.
6. Updates `reports/model_metrics.json` with full metrics.

---

## 23. How to Run the Application

```bash
streamlit run app.py
```

The application opens in a browser at `http://localhost:8501`.

The five navigation pages are:
- **Dashboard** – system overview and live metrics
- **Query Analyzer** – enter a message and see the classification result
- **Ticket History** – view all messages analyzed in this session; export as CSV
- **Model Performance** – accuracy metrics, confusion matrix, classification report
- **About Project** – academic documentation and demonstration guide

---

## 24. Sample Input/Output

**Input:**
```
I want a full refund for the broken item I received.
```

**Output:**
```
Predicted Category  : REFUND_REQUEST
Category Name       : Refund Request
Confidence          : 97.3%
Department          : Refund Department
Routing Status      : Auto-Routed
Reason              : Confidence (97.3%) meets the required threshold of 65%.
                      Ticket automatically assigned to Refund Department.
```

---

**Input:**
```
I have a problem with something.
```

**Output:**
```
Predicted Category  : GENERAL_INQUIRY
Confidence          : 42.1%
Department          : Manual Review / Human Support
Routing Status      : Manual Review
Reason              : Confidence (42.1%) is below the required threshold of 65%.
                      Ticket flagged for manual review.
```

---

**Input:**
```
(empty)
```

**Output:**
```
Routing Status      : Invalid Input
Reason              : Message is empty.
```

---

## 25. Limitations

1. **Statistical, not semantic:** The model counts word frequencies; it does not understand meaning, context, or intent the way a human does.
2. **Bag of words:** Word order within a sentence is only partially captured through bigrams. Sentences like "I did not receive a refund" and "I received a refund" may score similarly.
3. **Vocabulary boundary:** Messages containing vocabulary not seen in training data produce low-confidence predictions or are rejected.
4. **Synthetic data:** The training dataset was generated manually. Real-world customer messages may have different distributions of vocabulary and class frequency.
5. **Confidence calibration:** The maximum predicted probability is used as a confidence proxy. It is not a formally calibrated probability (the model may be overconfident or underconfident on out-of-distribution data).
6. **No online learning:** The model does not update itself from new incoming tickets at runtime.
7. **Single label:** Each message is assigned exactly one category. Borderline messages that span two categories (e.g., a payment issue that also requires an order cancellation) will only be assigned the dominant one.

---

## 26. Future Scope

- Train on real anonymised customer support data for better generalisation.
- Multi-label classification for queries that span multiple categories.
- Named entity recognition to extract order IDs, product names, and dates automatically.
- Sentiment analysis to flag urgent or emotionally charged tickets for priority handling.
- Online learning to improve the model from production traffic without full retraining.
- Multilingual support using lightweight word vectors (fastText).
- CRM integration for end-to-end automated ticket creation and assignment.
- Confidence calibration using Platt scaling or isotonic regression.

---

## 27. How to Demonstrate to a Mentor

### Pre-demo setup (run these commands before the presentation)

```bash
pip install -r requirements.txt
python -m src.generate_dataset
python -m src.train
python -m src.evaluate
streamlit run app.py
```

### Walk-through order

**1. Dashboard tab**
- Show the dataset record count (1,987 messages), 8 categories, and 92.46% accuracy.
- Explain that these are real metrics from a held-out test set, not fabricated numbers.
- Point to the System Status indicators to confirm everything is loaded.

**2. Query Analyzer tab – high-confidence example**
- Type: *"I want a full refund for the broken item I received."*
- Show the REFUND_REQUEST prediction, high confidence, and auto-routing to the Refund Department.
- Explain the confidence bar and what the threshold means.

**3. Query Analyzer tab – low-confidence example**
- Type: *"I have an issue."*
- Show manual review being triggered because the message is too vague.
- Explain why: the model cannot confidently distinguish which of the 8 categories applies.

**4. Query Analyzer tab – edge cases**
- Type an empty message → show the invalid input error.
- Type random letters → show that unrecognised vocabulary is handled gracefully.

**5. Ticket History tab**
- Show all the messages you just tested in the session log.
- Demonstrate the category filter and CSV export.

**6. Model Performance tab**
- Walk through the four metrics: accuracy, precision, recall, F1.
- Explain the confusion matrix: rows are true labels, columns are predicted labels.
- Note which categories have near-perfect scores (ORDER_CANCELLATION, PRODUCT_ISSUE) and which overlap slightly (ORDER_STATUS ↔ DELIVERY_ISSUE).

**7. About Project tab**
- Walk through the four methodology stages.
- Explain TF-IDF using the formula.
- Explain Logistic Regression as a linear classifier with a softmax output.
- State the limitations honestly.

### Key talking points

- "We built the entire pipeline from scratch — dataset, preprocessing, vectorisation, training, evaluation, and routing."
- "No external AI API was used. The model runs entirely on the local machine."
- "92.46% accuracy on 398 test messages the model has never seen."
- "The confidence threshold of 65% separates clear cases from ambiguous ones."
- "Negation words are preserved because 'my product is not working' and 'my product is working' have opposite meanings."

---

*NexTalk – Customer Support Intelligence · B.Tech AI & ML Project*
