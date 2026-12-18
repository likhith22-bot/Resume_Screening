# AI-Powered Resume Screening System

An intelligent Resume Screening System built using **Python, Natural Language Processing (NLP), Machine Learning, and Flask**. The application automatically analyzes uploaded resumes, extracts candidate information, and predicts the most suitable job category using a trained machine learning model.

## 🚀 Project Overview

Recruiters often receive a large number of resumes for different job positions. Manually reviewing each resume is time-consuming.

This project automates the initial resume screening process by using NLP techniques and machine learning to analyze resume content and classify candidates into suitable professional categories.

Users can upload resumes in PDF, DOCX, or TXT format and receive an automatically predicted job category.

## ✨ Key Features

- **Resume Upload:** Supports PDF, DOCX, and TXT formats.
- **Text Extraction:** Automatically extracts text from uploaded resumes.
- **Data Preprocessing:** Performs lowercase conversion, punctuation removal, tokenization, stopword removal, and lemmatization.
- **TF-IDF Vectorization:** Converts resume text into numerical features.
- **Machine Learning Classification:** Predicts the appropriate job category.
- **Candidate Information Extraction:** Extracts candidate name, email address, and phone number.
- **Web Interface:** Provides a simple and user-friendly interface using Flask.
- **Automated Screening:** Reduces manual resume-review effort.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| NLP | NLTK |
| Feature Extraction | TF-IDF |
| Machine Learning | Scikit-learn |
| Model Optimization | GridSearchCV |
| Backend | Flask |
| Document Processing | PyPDF, python-docx |
| Model Persistence | Pickle, Joblib |
| Frontend | HTML, CSS, Bootstrap |

## 🧠 Machine Learning Workflow

1. Collect and load the resume dataset.
2. Handle missing values and prepare the resume text.
3. Apply NLP preprocessing:
   - Convert text to lowercase.
   - Remove punctuation.
   - Tokenize words.
   - Remove English stopwords.
   - Apply lemmatization.
4. Apply TF-IDF vectorization to extract text features.
5. Split the dataset into training and testing sets.
6. Train machine learning classification algorithms.
7. Perform hyperparameter tuning using GridSearchCV.
8. Evaluate model performance.
9. Save the trained model and TF-IDF vectorizer.
10. Integrate the trained model with Flask for real-time resume prediction.

## 📂 Resume Categories

The application currently supports the following job categories:

- Data Analyst
- Cyber Security
- AI Engineer
- Data Science Engineer
- Gen AI Engineer
- Java Full Stack
- Python Full Stack
- DevOps

## 📁 Project Structure

```text
AI-Resume-Screening/
│
├── app.py
├── preprocess.py
├── Model.pkl
├── tfidf.pkl
├── loge_code.py
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── dataset/
│   └── resume_dataset.csv
│
├── requirements.txt
└── README.md
```

*Note: The dataset and generated model files may be excluded from the repository if they are large or contain sensitive information.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd AI-Resume-Screening
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Download NLTK Resources

```python
import nltk

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### 7. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## 📊 Application Workflow

```text
        Upload Resume
              |
              v
       Extract Resume Text
              |
              v
       NLP Preprocessing
              |
              v
        TF-IDF Vectorization
              |
              v
       Trained ML Model
              |
              v
       Predict Job Category
              |
              v
       Display Screening Result
```

## 🔮 Future Enhancements

- Resume ranking based on job descriptions.
- Job description and candidate skill matching.
- Resume score generation.
- Candidate ranking dashboard.
- Advanced NLP techniques using Word Embeddings and Transformers.
- Database integration for storing candidate information.
- Recruiter dashboard with screening analytics.

## 🎯 Project Objective

The primary objective of this project is to simplify and automate resume screening using Natural Language Processing and Machine Learning. It demonstrates how AI-based techniques can support recruitment processes by efficiently analyzing resume content and identifying relevant job categories.

## 👨‍💻 Author

**Likhith Naga Sai Tadikonda**

- GitHub: [likhith22-bot](https://github.com/likhith22-bot)
- LinkedIn: [Likhith Naga Sai Tadikonda](https://www.linkedin.com/in/likhith-naga-sai-tadikonda/)

---

⭐ If you find this project useful, consider giving it a star!
