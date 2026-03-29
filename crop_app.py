from flask import Flask, render_template, request, redirect, session
import sqlite3, os, json
from datetime import datetime
import numpy as np
import tensorflow as tf

app = Flask(__name__)
app.secret_key = "secret_key"

# ---------------- FOLDERS ----------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "model/ai_crop_detect_model.h5"

# ---------------- LOAD MODEL ----------------
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
else:
    model = None
    print("Model NOT found. Train first!")

# ---------------- LOAD LABELS ----------------
if os.path.exists("labels.json"):
    with open("labels.json", "r") as f:
        classes = json.load(f)
    print("Labels:", classes)
else:
    classes = ["Deficiency", "Diseased", "Healthy"]
    print("⚠ Using default labels")

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user TEXT,
        prediction TEXT,
        confidence REAL,
        image_path TEXT,
        timestamp TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()

# ---------------- AI PREDICTION ----------------
def analyze_crop_health(img_path):
    if model is None:
        return "Model not loaded", 0

    img = tf.keras.utils.load_img(img_path, target_size=(224,224))
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    print("Prediction vector:", prediction)

    class_idx = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100

    return classes[class_idx], round(confidence, 2)

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect("users.db")
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
        user = c.fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect("/dashboard")
        else:
            return "Invalid Login"

    return render_template("login.html")

# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        try:
            conn = sqlite3.connect("users.db")
            c = conn.cursor()
            c.execute("INSERT INTO users (username,password) VALUES (?,?)", (username, password))
            conn.commit()
            conn.close()
            return redirect("/")
        except:
            return "User already exists"

    return render_template("register.html")

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM history WHERE user=?", (session["user"],))
    total = c.fetchone()[0]
    conn.close()

    return render_template("dashboard.html", total=total)

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect("/")

    file = request.files.get("file")

    if not file or file.filename == "":
        return redirect("/dashboard")

    # Save image
    filename = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{file.filename}"
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    # FIX: correct path for browser
    image_path = "/" + path

    # Predict
    prediction, confidence = analyze_crop_health(path)

    # Save to DB
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO history (user, prediction, confidence, image_path, timestamp) VALUES (?,?,?,?,?)",
        (session["user"], prediction, confidence, image_path, datetime.now())
    )
    conn.commit()
    conn.close()

    # Count
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM history WHERE user=?", (session["user"],))
    total = c.fetchone()[0]
    conn.close()

    return render_template(
        "dashboard.html",
        total=total,
        prediction=prediction,
        confidence=confidence,
        image_path=image_path
    )

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)