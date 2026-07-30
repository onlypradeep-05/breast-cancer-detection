# 🩺 Breast Cancer Detection Web Application

An end-to-end Machine Learning web application designed to analyze diagnostic feature measurements from cell masses and predict whether a tumor sample is **Benign** or **Malignant**.

Built as part of my AI/ML internship project at **InternPe**, this project takes a trained classification model out of Jupyter Notebooks and turns it into a full-stack, cloud-deployed web app.

🌐 **Live Demo:** [https://breast-cancer-detection-tcgb.onrender.com](https://breast-cancer-detection-tcgb.onrender.com)  
📁 **GitHub Repository:** [https://github.com/onlypradeep-05/breast-cancer-detection](https://github.com/onlypradeep-05/breast-cancer-detection)

---

## 📸 Screenshots

| Single Patient Assessment | Interactive Dashboard |
| :---: | :---: |
| ![Home Page](assets/home.png) | ![Dashboard Page](assets/dashboard.png) |

| Assessment Result |
| :---: |
| ![Result Page](assets/result.jpeg) |

---

## 🚀 Features

* **Real-time Single Patient Assessment:** A clean input form wizard allowing users to manually enter cell measurements and get instant prediction results.
* **Batch CSV Upload:** Process multi-patient data at once by uploading a `.csv` file.
* **Interactive Dashboard:** 
  * **Visual Analytics:** Integrated **Chart.js** distribution graphs showing Benign vs. Malignant ratio.
  * **Interactive Patient Table:** Built with **DataTables** for instant searching, sorting, pagination, and color-coded status badges.
* **Result Export:** Ability to download generated batch predictions as a standalone `.csv` file.

---

## 🛠️ Tech Stack

* **Machine Learning & Data Processing:** Python, Scikit-Learn, Pandas, NumPy, Joblib
* **Backend:** Flask, Jinja2, Gunicorn
* **Frontend:** HTML5, CSS3, Bootstrap 5, Chart.js, DataTables
* **Deployment & Version Control:** Git, GitHub, Render

---

## 📂 Project Structure

```text
.
├── assets/                         # Webpage screenshot images for README
│   ├── dashboard.png
│   ├── home.png
│   └── result.jpeg
├── static/
│   └── style.css                   # Custom CSS styling
├── templates/
│   ├── about.html                  # Project information page
│   ├── base.html                   # Master layout template
│   ├── dashboard.html              # CSV upload & batch prediction dashboard
│   ├── index.html                  # Homepage / Single assessment form
│   └── result.html                 # Single prediction outcome page
├── Breast Cancer Classification.ipynb # Model training & EDA notebook
├── app.py                          # Flask application server
├── data.csv                        # Sample dataset
├── model.pkl                       # Trained Scikit-Learn classification model
├── Procfile                        # Gunicorn deployment config for Render
└── requirements.txt                # Python dependencies