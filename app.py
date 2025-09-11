from flask import Flask, render_template, Response, jsonify
from main import main, LATEST, SLOCK

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    # Switch between webcam (0) and video file ("../static/fight.mp4")
    return Response(main(output=True, cam="../static/fight.mp4"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/data")
def data():
    with SLOCK:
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
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=False)
