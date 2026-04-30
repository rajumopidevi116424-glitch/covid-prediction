import os
from pathlib import Path
import json
import sqlite3
import warnings

import joblib
import pandas as pd
from flask import Flask, Response, flash, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "adaboost_model.pkl"
PRIMARY_DB_PATH = BASE_DIR / "covid_predictions.db"
WORKSPACE_DB_PATH = BASE_DIR / ".runtime" / "covid_predictions.db"
FALLBACK_DB_PATH = Path(os.environ.get("LOCALAPPDATA", BASE_DIR)) / "ADABOOST" / "covid_predictions.db"
JSON_DB_PATH = BASE_DIR / ".runtime" / "records.json"

app = Flask(__name__)
app.config["SECRET_KEY"] = "adaboost-demo-secret"
MODEL_WARNING = None


def load_model_and_features():
    global MODEL_WARNING

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            loaded_model = joblib.load(MODEL_PATH)

        names = list(getattr(loaded_model, "feature_names_in_", []))
        for warning in caught_warnings:
            message = str(warning.message)
            if "InconsistentVersionWarning" in warning.category.__name__ or "unpickle estimator" in message:
                MODEL_WARNING = (
                    "The model was trained with scikit-learn 1.6.1 and is currently running on a newer "
                    "version. Predictions may still work, but the safest option is to install "
                    "`scikit-learn==1.6.1`."
                )
                break
        return loaded_model, names, None
    except FileNotFoundError:
        return None, [], f"Model file not found at {MODEL_PATH}."
    except ModuleNotFoundError as exc:
        dependency = getattr(exc, "name", "a required package")
        return None, [], f"Missing dependency: {dependency}. Install the project requirements first."
    except Exception as exc:  # pragma: no cover - defensive startup guard
        return None, [], f"Unable to load the model: {exc}"


MODEL, FEATURE_NAMES, MODEL_ERROR = load_model_and_features()
PREDICTION_NOTICE = None
DB_PATH = PRIMARY_DB_PATH
DB_ERROR = None
DB_NOTICE = None
STORAGE_MODE = "sqlite"

if MODEL is None:
    PREDICTION_NOTICE = (
        (MODEL_ERROR or "The trained model is unavailable.")
        + " The app will use a rule-based fallback predictor until the model dependency is installed."
    )


def prepare_database_path():
    global DB_PATH
    global DB_ERROR
    global DB_NOTICE
    global STORAGE_MODE

    candidates = [PRIMARY_DB_PATH, WORKSPACE_DB_PATH, FALLBACK_DB_PATH]
    errors = []

    for candidate in candidates:
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(candidate) as conn:
                conn.execute("CREATE TABLE IF NOT EXISTS healthcheck (id INTEGER PRIMARY KEY)")
                conn.execute("DROP TABLE healthcheck")
            DB_PATH = candidate
            DB_ERROR = None
            DB_NOTICE = None
            STORAGE_MODE = "sqlite"
            return
        except (OSError, sqlite3.Error) as exc:
            errors.append(f"{candidate}: {exc}")

    try:
        JSON_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not JSON_DB_PATH.exists():
            JSON_DB_PATH.write_text("[]", encoding="utf-8")
        DB_PATH = JSON_DB_PATH
        DB_ERROR = None
        DB_NOTICE = "SQLite is unavailable in this environment, so the app is using JSON file storage instead."
        STORAGE_MODE = "json"
        return
    except OSError as exc:
        errors.append(f"{JSON_DB_PATH}: {exc}")

    DB_ERROR = "Storage unavailable. " + " | ".join(errors)
    DB_NOTICE = None


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    if STORAGE_MODE != "sqlite":
        return

    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                age INTEGER NOT NULL,
                spo2 INTEGER NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL
            )
            """
        )


def fetch_records():
    if DB_ERROR is not None:
        return []

    if STORAGE_MODE == "json":
        return read_json_records()

    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT id, age, spo2, prediction, probability FROM records ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def read_json_records():
    try:
        return json.loads(Path(DB_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def write_json_records(records):
    Path(DB_PATH).write_text(json.dumps(records, indent=2), encoding="utf-8")


def insert_record(age, spo2, prediction, probability):
    if STORAGE_MODE == "sqlite":
        with get_db_connection() as conn:
            conn.execute(
                "INSERT INTO records (age, spo2, prediction, probability) VALUES (?, ?, ?, ?)",
                (age, spo2, prediction, probability),
            )
        return

    records = read_json_records()
    next_id = max((record["id"] for record in records), default=0) + 1
    records.insert(
        0,
        {
            "id": next_id,
            "age": age,
            "spo2": spo2,
            "prediction": prediction,
            "probability": probability,
        },
    )
    write_json_records(records)


def delete_record(record_id):
    if STORAGE_MODE == "sqlite":
        with get_db_connection() as conn:
            conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
        return

    records = [record for record in read_json_records() if record["id"] != record_id]
    write_json_records(records)


def parse_numeric_field(form_data, field_name, label, cast_type=float, minimum=None, maximum=None):
    raw_value = form_data.get(field_name, "").strip()
    if raw_value == "":
        raise ValueError(f"{label} is required.")

    try:
        value = cast_type(raw_value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid number.") from exc

    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}.")

    return value


def build_model_input(form_data):
    if not FEATURE_NAMES:
        raise RuntimeError("Model features are unavailable because the model could not be loaded.")

    input_frame = pd.DataFrame(0.0, index=[0], columns=FEATURE_NAMES)
    for column in FEATURE_NAMES:
        if column in form_data:
            input_frame.at[0, column] = pd.to_numeric(form_data[column], errors="coerce")

    input_frame = input_frame.fillna(0.0)
    return input_frame


def predict_with_fallback(age, spo2, temp, respiratory_rate):
    score = 0

    if spo2 < 92:
        score += 3
    elif spo2 < 95:
        score += 2

    if respiratory_rate >= 30:
        score += 3
    elif respiratory_rate >= 24:
        score += 2
    elif respiratory_rate >= 20:
        score += 1

    if temp >= 102:
        score += 2
    elif temp >= 100.4:
        score += 1

    if age >= 65:
        score += 2
    elif age >= 50:
        score += 1

    prediction = 1 if score >= 4 else 0
    confidence = min(0.55 + (score * 0.08), 0.95)
    probability = confidence if prediction == 1 else max(0.95 - (score * 0.08), 0.55)
    return prediction, probability


prepare_database_path()
if DB_ERROR is None:
    init_db()


@app.route("/")
def index():
    return render_template(
        "index.html",
        records=fetch_records(),
        model_ready=MODEL is not None,
        model_error=MODEL_ERROR,
        prediction_notice=PREDICTION_NOTICE,
        model_warning=MODEL_WARNING,
        db_ready=DB_ERROR is None,
        db_error=DB_ERROR,
        db_notice=DB_NOTICE,
        db_path=str(DB_PATH),
    )


@app.route("/predict", methods=["POST"])
def predict():
    if DB_ERROR is not None:
        flash(DB_ERROR, "error")
        return redirect(url_for("index"))

    form_data = request.form.to_dict()

    try:
        age = parse_numeric_field(form_data, "Age", "Age", int, 0, 120)
        spo2 = parse_numeric_field(form_data, "SPO2", "SPO2", int, 0, 100)
        temp = parse_numeric_field(form_data, "Temp", "Temperature", float, 80, 120)
        respiratory_rate = parse_numeric_field(
            form_data,
            "Respiratory rate(breaths per minute)",
            "Respiratory rate",
            int,
            5,
            80,
        )

        if MODEL is not None:
            processed_input = build_model_input(form_data)
            prediction = int(MODEL.predict(processed_input)[0])
            probability = float(MODEL.predict_proba(processed_input)[0][prediction])
            source = "model"
        else:
            prediction, probability = predict_with_fallback(age, spo2, temp, respiratory_rate)
            source = "fallback"
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    except Exception as exc:  # pragma: no cover - runtime safety
        flash(f"Prediction failed: {exc}", "error")
        return redirect(url_for("index"))

    insert_record(age, spo2, prediction, probability)

    label = "Severe" if prediction == 1 else "Normal"
    source_text = "trained model" if source == "model" else "fallback rules"
    flash(
        f"Prediction saved successfully: {label} ({probability:.1%} confidence, {source_text}).",
        "success",
    )
    return redirect(url_for("index"))


@app.post("/delete/<int:record_id>")
def delete(record_id):
    if DB_ERROR is not None:
        flash(DB_ERROR, "error")
        return redirect(url_for("index"))

    delete_record(record_id)

    flash("Record deleted.", "success")
    return redirect(url_for("index"))


@app.get("/favicon.ico")
def favicon():
    return Response(status=204)


@app.get("/.well-known/appspecific/com.chrome.devtools.json")
def chrome_devtools_probe():
    return Response(status=204)


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
    app.run(debug=debug_mode, use_reloader=False)
