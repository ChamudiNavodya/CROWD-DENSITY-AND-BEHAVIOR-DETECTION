# app.py
from flask import Flask, render_template, Response, jsonify
from main import main, LATEST, SLOCK

app = Flask(__name__)

def frame_stream():
    for frame in main(output=True, fps_limit=0):   # set fps_limit=12 on weak CPU
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(frame_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/data")
def data():
    with SLOCK:
        # frontend expects these keys
        return jsonify({
            "count": LATEST["count"],
            "density": f'{LATEST["density_value"]:.2f} people/m²',
            "density_level": LATEST["density_level"],
            "capacity_ratio": round(LATEST["capacity_ratio"], 2),
            "abnormal": LATEST["abnormal"],
            "abnormal_label": LATEST["abnormal_label"],
            "abnormal_conf": round(LATEST["abnormal_conf"], 2),
            "last_alert_ts": LATEST["last_alert_ts"],
        })

if __name__ == "__main__":
    app.run(debug=True, threaded=True)
