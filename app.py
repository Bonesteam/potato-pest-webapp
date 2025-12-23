from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
MODEL_PATH = "potato_pest_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

class_indices = {
    'SL01 Agrotis ipsilon (Hufnagel)': 0,
    'SL02 Amrasca devastans (Distant)': 1,
    'SL03 Aphis gossypii Glover': 2,
    'SL05 Bemisia tabaci (Gennadius)': 3,
    'SL06 Brachytrypes portentosus Lichtenstein': 4,
    'SL10 Epilachna vigintioctopunctata (Fabricius)': 5,
    'SL15 Myzus persicae (Sulzer)': 6,
    'SL17 Phthorimaea operculella (Zeller)': 7
}

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224,224))
    x = image.img_to_array(img)/255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)
    idx = np.argmax(preds[0])
    inv_map = {v:k for k,v in class_indices.items()}
    return inv_map[idx], float(preds[0][idx])

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        f = request.files['file']
        filepath = os.path.join("uploads", f.filename)
        os.makedirs("uploads", exist_ok=True)
        f.save(filepath)
        pred_class, prob = predict_image(filepath)
        return render_template("index.html", pred_class=pred_class, prob=prob)
    return render_template("index.html", pred_class=None)

if __name__ == "__main__":
    app.run(debug=True)
