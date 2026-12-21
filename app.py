
import io
import re
import pickle
import joblib
import pandas as pd

from docx import Document
from flask import Flask, render_template, request
from pypdf import PdfReader

from preprocess import preprocess1, tfidf_predict

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

def extract_text(file):

    name = file.filename.lower()
    data = io.BytesIO(file.read())

    if name.endswith(".pdf"):
        return "\n".join(
            page.extract_text() or ""
            for page in PdfReader(data).pages
        )

    if name.endswith(".docx"):
        doc = Document(data)
        lines = [p.text for p in doc.paragraphs]

        for table in doc.tables:
            lines += [
                cell.text
                for row in table.rows
                for cell in row.cells
            ]

        return "\n".join(lines)

    if name.endswith(".txt"):
        return data.read().decode("utf-8", errors="ignore")

    raise ValueError("Upload a PDF, DOCX or TXT file.")

def extract_email(text):
    match = re.search(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", text)
    return match.group(0) if match else "Not found"

def extract_phone(text):
    for match in re.finditer(r"\+?\(?\d[\d \-().]{8,16}\d", text):
        if 10 <= len(re.sub(r"\D", "", match.group(0))) <= 13:
            return match.group(0).strip()

    return "Not found"

def extract_name(text):

    skip = {"resume", "curriculum vitae", "cv", "profile", "summary"}

    for line in text.splitlines()[:10]:
        line = " ".join(line.split())

        if (
            line.lower() not in skip
            and 1 <= len(line.split()) <= 4
            and re.fullmatch(r"[A-Za-z .'-]{3,40}", line)
        ):
            return line.title()

    return "Not found"

def predict(text):

    x = pd.Series([text], name="Resume_Content")

    x = preprocess1(x)

    # tfidf_obj = joblib.load("tfidf.pkl")
    # model = joblib.load("Model.pkl")
    with open('tfidf.pkl', 'rb') as f:
        tfidf_obj = pickle.load(f)
    with open('Model.pkl', 'rb') as m:
        model = pickle.load(m)


    x = tfidf_predict(x, tfidf_obj)

    target = model.predict(x)[0]

    labels = [
        "Data Analyst",
        "Cyber Security",
        "AI Engineer",
        "Data Science Engineer",
        "Gen AI Engineer",
        "Java Full Stack",
        "Python Full Stack",
        "DevOps"
    ]

    return labels[int(target)]

@app.route("/", methods=["GET", "POST"])
def index():

    result = error = None

    if request.method == "POST":

        file = request.files.get("resume")

        try:
            if not file or not file.filename:
                raise ValueError("Choose a resume file first.")

            text = extract_text(file)

            if not text.strip():
                raise ValueError(
                    "No text found. Scanned image resumes need OCR."
                )

            result = {
                "name": extract_name(text),
                "email": extract_email(text),
                "phone": extract_phone(text),
                "prediction": predict(text)
            }

        except Exception as e:
            app.logger.exception("Screening failed")
            error = str(e)

    return render_template(
        "index.html",
        result=result,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)