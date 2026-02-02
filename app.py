from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import subprocess, sys, os

app = Flask(__name__)

modelo = tf.keras.models.load_model("celsius_fahrenheit_model.keras")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    celsius = float(data["value"])
    result = modelo.predict(np.array([celsius]))
    return jsonify({
        "celsius": celsius,
        "fahrenheit": float(result[0][0])
    })

@app.route("/train", methods=["POST"])
def train():
    try:
        script = os.path.join(os.path.dirname(__file__), "training.py")
        subprocess.check_call([sys.executable, script])
        return jsonify({"status": "ok", "message": "training.py executed"})
    except subprocess.CalledProcessError as e:
        return jsonify({"status": "error", "code": e.returncode}), 500
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

app.run()
if __name__ == "__main__":
    app.run(debug=True)