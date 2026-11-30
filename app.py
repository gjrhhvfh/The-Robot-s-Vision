import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# --- Инициализация ArUco (только для кубика) ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

# HTML для теста (камера телефона + отправка на сервер)
HTML = '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Cozmo Vision Test (Render)</title>
    <style>
        body { font-family: sans-serif; background: #1a1a1a; color: #fff; text-align: center; padding: 10px; }
        video { width: 100%; max-width: 400px; border-radius: 10px; border: 2px solid #333; }
        canvas { display: none; }
        button { padding: 12px 24px; font-size: 16px; margin: 10px; border: none; border-radius: 8px; cursor: pointer; }
        #startBtn { background: #00c853; color: white; }
        #stopBtn { background: #d50000; color: white; }
        #result { background: #111; padding: 15px; border-radius: 8px; text-align: left; font-size: 12px; white-space: pre-wrap; margin-top: 15px; min-height: 100px; }
    </style>
</head>
<body>
    <h3>Тест на Render 📸</h3>
    <video id="video" autoplay playsinline muted></video>
    <canvas id="canvas"></canvas>
    <div>
        <button id="startBtn" onclick="startTest()">▶ Старт</button>
        <button id="stopBtn" onclick="stopTest()" disabled>⏹ Стоп</button>
    </div>
    <pre id="result">Ожидание...</pre>

    <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const resultEl = document.getElementById('result');
        let intervalId = null;

        async function startTest() {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
                video.srcObject = stream;
                document.getElementById('startBtn').disabled = true;
                document.getElementById('stopBtn').disabled = false;
                
                video.onloadedmetadata = () => {
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                };

                intervalId = setInterval(captureAndSend, 1500);
            } catch (e) {
                alert('Ошибка камеры: ' + e.message);
            }
        }

        function stopTest() {
            if (intervalId) clearInterval(intervalId);
            if (video.srcObject) {
                video.srcObject.getTracks().forEach(t => t.stop());
                video.srcObject = null;
            }
            document.getElementById('startBtn').disabled = false;
            document.getElementById('stopBtn').disabled = true;
        }

        function captureAndSend() {
            if (!video.videoWidth) return;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            
            canvas.toBlob(async (blob) => {
                const formData = new FormData();
                formData.append('image', blob, 'frame.jpg');
                try {
                    const resp = await fetch('/analyze', { method: 'POST', body: formData });
                    const data = await resp.json();
                    resultEl.textContent = JSON.stringify(data, null, 2);
                } catch (e) {
                    resultEl.textContent = 'Ошибка сети: ' + e.message;
                }
            }, 'image/jpeg', 0.8);
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/analyze', methods=['POST'])
def analyze():
    file = request.files.get('image')
    if not file:
        return jsonify({"error": "No image"}), 400
    
    np_arr = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    result = {
        "cube": {"detected": False, "ids": []},
        "person": {"note": "MediaPipe отключён на Render (мало RAM)"},
        "object": {"note": "YOLO отключён на Render (мало RAM)"},
        "edge": {"near_edge": False}
    }

    # --- 1. ArUco (Кубик) ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is not None:
        result["cube"]["detected"] = True
        result["cube"]["ids"] = ids.flatten().tolist()

    # --- 4. Край стола (упрощённо) ---
    # Ищем горизонтальные линии в нижней трети кадра
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=150, maxLineGap=20)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) < 10 and y1 > frame.shape[0] * 0.7: # Нижняя часть
                result["edge"]["near_edge"] = True
                break

    return jsonify(result)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
