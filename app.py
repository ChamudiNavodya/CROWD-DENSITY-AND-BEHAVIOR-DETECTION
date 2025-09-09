from flask import Flask, render_template, Response, jsonify
from main import main

app = Flask(__name__)

def generate():
    for frame in main(output=True):
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/data')
def data():
    try:
        with open("crowd_data.txt", "r") as f:
            lines = f.readlines()
            count = lines[0].split(":")[1].strip()
            density = lines[1].split(":")[1].strip()
            status = lines[2].split(":")[1].strip()
            return jsonify({
                "count": count,
                "density": density,
                "status": status
            })
    except:
        return jsonify({
            "count": "0",
            "density": "Loading...",
            "status": "Loading..."
        })

if __name__ == "__main__":
    app.run(debug=True)
