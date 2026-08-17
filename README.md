# 🛡️ SpamShield — SMS Spam Detection Using Machine Learning

SpamShield is a machine learning-based SMS spam detection system that classifies text messages as **Ham (legitimate)** or **Spam**.

The project applies **Natural Language Processing (NLP)** and **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert SMS messages into numerical features. Three machine learning classification algorithms were trained and compared:

* Multinomial Naive Bayes
* Logistic Regression
* Linear SVM

After evaluating all three models, **Linear SVM was selected as the final model**, achieving **97.78% accuracy** and a **90.69% F1 Score** on the cleaned dataset.

The final model is integrated into a **Streamlit web application**, allowing users to enter an SMS message and instantly receive a Ham/Spam prediction.

---

## 📌 Project Overview

Spam messages are commonly used for unwanted advertisements, fraudulent offers, fake prizes, phishing attempts, and other deceptive communication.

SpamShield demonstrates how traditional machine learning and NLP techniques can be used to automatically identify spam messages.

### ✨ Key Features

* 📱 SMS spam classification
* 🧹 Duplicate removal and basic data cleaning
* 🔤 TF-IDF text feature extraction
* 🤖 Comparison of three machine learning algorithms
* 📊 Accuracy, Precision, Recall, and F1 Score evaluation
* 📉 Confusion matrix analysis
* 🏆 Linear SVM selected as the final model
* 💾 Saved trained model and TF-IDF vectorizer
* 🌐 Interactive Streamlit web application
* 🧪 Tested with different Ham and Spam messages

---

## 🎯 Problem Statement

With the increasing use of mobile messaging, users receive large numbers of unwanted and potentially harmful SMS messages.

Manually identifying spam messages can be difficult, especially when spam is designed to look like legitimate communication.

The goal of SpamShield is to build a machine learning system that can:

1. Learn patterns from previously labelled SMS messages.
2. Convert text into numerical features.
3. Classify new messages as **Ham** or **Spam**.
4. Provide the prediction through a simple user interface.

---

## 📂 Dataset

SpamShield uses the **SMS Spam Collection** dataset.

The original dataset contains:

* **5,572 SMS messages**
* **4,825 Ham messages**
* **747 Spam messages**

The dataset contains two columns:

| Column    | Description                   |
| --------- | ----------------------------- |
| `label`   | Message category: Ham or Spam |
| `message` | SMS message text              |

For machine learning, the labels were encoded as:

```text
Ham  → 0
Spam → 1
```

### 🧹 Duplicate Removal

Duplicate messages were removed before final model training:

```python
df_clean = df.drop_duplicates().copy()
```

After removing duplicates, the final dataset contained:

* **5,169 unique messages**
* **4,516 Ham messages**
* **653 Spam messages**

### 📥 Dataset Setup

The dataset is **not included in this GitHub repository**.

To run the notebook locally, download the **SMS Spam Collection** dataset and place the `SMSSpamCollection` file inside the following folder:

```text
SpamShield/
└── dataset/
    └── SMSSpamCollection
```

The notebook expects the dataset at:

```text
../dataset/SMSSpamCollection
```

---

## 🧹 Data Preprocessing

The following preprocessing and exploratory steps were performed:

1. Loaded the dataset using Pandas.
2. Examined the dataset structure.
3. Checked data types and missing values.
4. Checked duplicate records.
5. Removed duplicate messages.
6. Analyzed Ham/Spam class distribution.
7. Analyzed message length.
8. Converted Ham/Spam labels into numerical values.

The cleaned dataset was then used for the final machine learning pipeline.

---

## 🔀 Train-Test Split

The cleaned dataset was divided into training and testing sets using an **80/20 stratified split**.

```python
train_test_split(
    X_final,
    y_final,
    test_size=0.2,
    random_state=42,
    stratify=y_final
)
```

### Final Split

| Dataset  | Messages |
| -------- | -------: |
| Training |    4,135 |
| Testing  |    1,034 |

`stratify=y_final` was used to preserve the Ham/Spam class distribution across the training and testing sets.

---

## 🔤 TF-IDF Feature Extraction

Machine learning models cannot directly process raw text.

Therefore, SpamShield uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to transform SMS messages into numerical feature vectors.

The vectorizer used was:

```python
TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)
```

The final TF-IDF representation contained:

```text
Training: 4,135 × 7,414
Testing:  1,034 × 7,414
```

Therefore, the final model was trained using **7,414 TF-IDF features**.

---

## 🤖 Machine Learning Models

Three machine learning classification algorithms were trained and evaluated.

### 1. Multinomial Naive Bayes

```python
MultinomialNB()
```

Multinomial Naive Bayes is a probabilistic classification algorithm that is commonly used for text classification tasks.

### 2. Logistic Regression

```python
LogisticRegression(max_iter=1000)
```

Logistic Regression is a widely used classification algorithm that performs well with high-dimensional numerical features such as TF-IDF representations.

### 3. Linear SVM

```python
LinearSVC()
```

Linear Support Vector Machine is particularly suitable for high-dimensional classification problems, making it a strong choice for text classification.

---

## 📊 Model Evaluation

The models were evaluated using four standard classification metrics:

* **Accuracy**
* **Precision**
* **Recall**
* **F1 Score**

### 🏆 Final Model Results

| Model                   |   Accuracy |  Precision |     Recall |   F1 Score |
| ----------------------- | ---------: | ---------: | ---------: | ---------: |
| Multinomial Naive Bayes |     96.71% |    100.00% |     74.05% |     85.09% |
| Logistic Regression     |     95.65% |     97.78% |     67.18% |     79.64% |
| **Linear SVM**          | **97.78%** | **96.55%** | **85.50%** | **90.69%** |

### 🥇 Selected Model: Linear SVM

**Linear SVM** was selected as the final SpamShield model because it achieved the best overall performance among the three models.

It achieved:

```text
Accuracy  : 97.78%
Precision : 96.55%
Recall    : 85.50%
F1 Score  : 90.69%
```

The earlier experimental model results are not used as the final project results. The values above come from the **cleaned 5,169-message dataset** and the final 80/20 stratified split.

---

## 📉 Confusion Matrix

The final Linear SVM produced the following confusion matrix on the 1,034-message test set:

```text
                 Predicted
                 Ham   Spam

Actual Ham       899    4
Actual Spam       19  112
```

### Interpretation

* **899 True Negatives (TN)** — Ham messages correctly classified as Ham.
* **4 False Positives (FP)** — Ham messages incorrectly classified as Spam.
* **19 False Negatives (FN)** — Spam messages incorrectly classified as Ham.
* **112 True Positives (TP)** — Spam messages correctly classified as Spam.

This resulted in:

```text
Accuracy  = 97.78%
Precision = 96.55%
Recall    = 85.50%
F1 Score  = 90.69%
```

---

## 🖥️ Streamlit Application

The final Linear SVM model was integrated into a Streamlit application.

The application allows a user to:

1. Enter an SMS message.
2. Click **Check Message**.
3. Convert the message into TF-IDF features.
4. Pass the features to the trained Linear SVM.
5. Display the predicted category.

### Example — Spam

```text
Input:
Congratulations! You have won a free prize. Click now to claim your reward!

Output:
🚨 SPAM MESSAGE
```

### Example — Ham

```text
Input:
Hey, I'll reach home by 7 PM. See you soon.

Output:
✅ HAM MESSAGE
```

The application loads the saved model and TF-IDF vectorizer rather than retraining the model every time the application starts.

---

## 🧪 Application Testing

The Streamlit application was tested using different types of manually created SMS messages, including:

* Normal conversations
* Appointment/reminder messages
* Promotional messages
* Prize-related messages
* Casual messages
* Urgent spam messages

The tested examples were correctly classified by the application.

These application tests are separate from the official model evaluation. The reported **97.78% accuracy** comes from the held-out test set of 1,034 messages.

---

## 💾 Saved Model Files

The trained components are saved using Joblib:

```text
model/
├── spamshield_svm.pkl
└── spamshield_tfidf.pkl
```

### `spamshield_svm.pkl`

Contains the trained **Linear SVM** classification model.

### `spamshield_tfidf.pkl`

Contains the fitted **TF-IDF vectorizer** used to transform new SMS messages into the same feature representation used during model training.

---

## 📁 Project Structure

```text
SpamShield/
│
├── .venv/                         # Local virtual environment (not uploaded)
│
├── dataset/                       # Local dataset (not uploaded)
│   └── SMSSpamCollection
│
├── model/
│   ├── spamshield_svm.pkl         # Final Linear SVM model
│   └── spamshield_tfidf.pkl       # Final TF-IDF vectorizer
│
├── notebooks/
│   └── SpamShield_Exploration.ipynb
│
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

### Important Files

| File                           | Purpose                            |
| ------------------------------ | ---------------------------------- |
| `app.py`                       | Streamlit application              |
| `SpamShield_Exploration.ipynb` | Complete machine learning workflow |
| `model/spamshield_svm.pkl`     | Trained Linear SVM model           |
| `model/spamshield_tfidf.pkl`   | Trained TF-IDF vectorizer          |
| `requirements.txt`             | Required Python packages           |
| `.gitignore`                   | Files excluded from Git            |

The `dataset/` folder and `.venv/` folder are kept locally and excluded from GitHub.

---

## ⚙️ Installation

### 1. Clone the Repository

Replace the placeholder repository URL with your actual GitHub repository URL:

```bash
git clone https://github.com/your-username/SpamShield.git
cd SpamShield
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

#### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📥 Add the Dataset

The dataset is excluded from the repository.

Create the following folder structure if it does not already exist:

```text
SpamShield/
└── dataset/
    └── SMSSpamCollection
```

Place the downloaded `SMSSpamCollection` file inside the `dataset` folder.

The notebook can then access the dataset using:

```python
pd.read_csv(
    "../dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)
```

---

## ▶️ Run the Streamlit Application

From the project root directory:

```bash
streamlit run app.py
```

The Streamlit application will open in your web browser.

Enter an SMS message and click:

```text
🔍 Check Message
```

The application will classify the message as:

```text
HAM
```

or:

```text
SPAM
```

---

## 🧠 Machine Learning Workflow

The complete SpamShield workflow can be summarized as:

```text
SMS Spam Collection Dataset
            ↓
       Data Exploration
            ↓
      Duplicate Removal
            ↓
       Label Encoding
            ↓
      Train-Test Split
            ↓
          TF-IDF
            ↓
    ┌───────┼────────┐
    ↓       ↓        ↓
 Naive   Logistic   Linear
 Bayes   Regression  SVM
    ↓       ↓        ↓
    └───────┼────────┘
            ↓
       Model Evaluation
            ↓
     Confusion Matrix
            ↓
    Select Linear SVM
            ↓
       Save Model
            ↓
     Streamlit Application
            ↓
       HAM / SPAM
```

---

## 📚 Concepts Demonstrated

SpamShield brings together several important machine learning and NLP concepts:

* Data loading and exploration
* Data cleaning
* Duplicate removal
* Label encoding
* Train-test splitting
* Stratified sampling
* Text classification
* TF-IDF
* Multinomial Naive Bayes
* Logistic Regression
* Linear SVM
* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Model comparison
* Model serialization using Joblib
* Streamlit application development

---

## 🚀 Future Improvements

Possible future improvements include:

* Improving text preprocessing
* Experimenting with additional NLP techniques
* Hyperparameter tuning
* Testing additional classification algorithms
* Handling more diverse and modern spam messages
* Adding prediction confidence or decision scores
* Improving the Streamlit user interface
* Deploying the application online
* Expanding the training dataset with newer SMS spam examples
* Adding a larger real-world evaluation dataset

---

## 🎯 Conclusion

SpamShield demonstrates how traditional machine learning techniques can be applied effectively to an NLP-based text classification problem.

Three machine learning models were trained and compared using TF-IDF features. Among them, **Linear SVM achieved the best overall performance**, with:

```text
97.78% Accuracy
96.55% Precision
85.50% Recall
90.69% F1 Score
```

The final Linear SVM model was integrated into a Streamlit application, transforming the machine learning workflow into a simple interactive SMS spam detection system.

SpamShield serves as a practical demonstration of how concepts such as **data preprocessing, TF-IDF, classification algorithms, model evaluation, and deployment** can be combined to build a complete machine learning project.

---

## 👩‍💻 Author


B.Tech — Computer Science & Engineering