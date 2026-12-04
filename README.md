# LungScan AI: Lung Disease Prediction from Chest X-rays

A Flask web application that predicts lung disease from chest X-ray images using a deep learning model (MobileNetV2 transfer learning). It has separate **Admin** and **User** areas, with training metrics, prediction history, charts and confusion matrices.

> **Disclaimer:** This is an educational project. It is not a medical diagnosis tool.

---

## Features

**User**
- Register and log in
- Upload a chest X-ray and get the predicted disease with a confidence score
- View prediction history with image thumbnails
- Personal charts: predictions by class and a confusion matrix (when the actual label is selected)

**Admin**
- Dashboard with total users, total predictions, accuracy, precision, recall and F1-score
- Training history graph (accuracy and loss) and confusion matrix
- Train the model on a dataset folder, test it on a test folder, or upload model files trained in Google Colab
- Live training and testing status
- Table of recent predictions from all users

---

## Tech Stack

| Area | Tools |
|---|---|
| Backend | Python, Flask |
| Machine learning | TensorFlow / Keras, MobileNetV2, scikit-learn |
| Database | SQLite |
| Frontend | HTML, CSS, Chart.js |
| Training | Google Colab (GPU) |

---

## Dataset

[COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) from Kaggle.

Classes: `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`

The Colab notebook downloads the dataset automatically, so no Kaggle token is needed.

---

## Project Structure

```
lungscan/
├── app.py                # Flask routes (login, register, user, admin)
├── ml.py                 # Model training, testing and prediction
├── colab_train.ipynb     # Colab notebook to train the model
├── requirements.txt      # Python packages
├── models/               # lung_model.keras, class_names.json, metrics.json
├── templates/            # HTML pages
├── static/style.css      # Styling
└── uploads/              # Uploaded X-rays (created automatically)
```

---

## Setup and Run

### 1. Train the model in Google Colab
1. Open [Google Colab](https://colab.research.google.com) and upload `colab_train.ipynb`.
2. Go to **Runtime, then Change runtime type**, and select **T4 GPU**.
3. Click **Runtime, then Run all**. When it finishes, `lung_model_files.zip` is downloaded.
4. Extract it. You will get `lung_model.keras`, `class_names.json` and `metrics.json`.

### 2. Install the project
Requires Python 3.10, 3.11 or 3.12.

```bash
git clone https://github.com/reshmika2020/lungscan.git
cd lungscan
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add the model files
Copy the three files from Colab into the `models` folder.

### 4. Start the app
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

---

## Default Admin Login

| Email | Password |
|---|---|
| admin@lung.com | admin123 |

Change the password and the `secret_key` in `app.py` before using the project publicly.
New users can sign up from the **Register** page and get the user role.

---

## Screenshots

### Login
![Login](login.png)

### Register
![Register](register.png)

### Dashboard
![Dashboard](dashboard.png)

### Prediction Result
![Result](Result.png)

---

## Model Results

| Metric | Value |
|---|---|
| Accuracy | add your value |
| Precision | add your value |
| Recall | add your value |
| F1-score | add your value |

Copy these values from the Colab output or the admin page.

---

## Author

**reshmika2020**
GitHub: [github.com/reshmika2020](https://github.com/reshmika2020)
