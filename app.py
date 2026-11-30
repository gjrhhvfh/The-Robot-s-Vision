import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# --- Инициализация ArUco (для кубика) ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
# Жесткая фильтрация, чтобы кубик не находился в проводах
aruco_params.minMarkerPerimeterRate = 0.05
aruco_params.maxMarkerPerimeterRate = 4.0
aruco_params.polygonalApproxAccuracyRate = 0.05
aruco_params.errorCorrectionRate = 0.6

detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

HTML = '''
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Зрение робота v3 (Без маркеров края)</title>
    <style>
        body { font-family: sans-serif; background: #121212; color: #e0e0e0; text-align: center; padding: 10px; margin: 0; }
        video { width: 100%; max-width: 400px; border-radius: 12px; border: 2px solid #333; background: #000; }
        canvas { display: none; }
        .controls { margin: 15px 0; }
        button { padding: 12px 24px; font-size: 16px; margin: 0 5px; border: none; border-radius: 8px; cursor: pointer; font-weight: bold; }
        #startBtn { background: #00c853; color: white; }
        #stopBtn { background: #d50000; color: white; }
        .human-readable { background: #1e1e1e; border: 1px solid #333; border-radius: 10px; padding: 15px; margin: 15px auto; max-width: 400px; text-align: left; font-size: 16px; line-height: 1.5; }
        .human-readable span { color: #00e676; font-weight: bold; }
        .human-readable .warn { color: #ff5252; font-weight: bold; }
        details { background: #111; border-radius: 8px; padding: 10px; margin: 10px auto; max-width: 400px; text-align: left; border: 1px solid #333; }
        summary { cursor: pointer; color: #888; font-size: 14px; }
        pre { margin: 10px 0 0 0; font-size: 12px; color: #a5d6a7; overflow-x: auto; }
    </style>
</head>
<body>
    <h3>🤖 Тест зрения v3</h3>
    <video id="video" autoplay playsinline muted></video>
    <canvas id="canvas"></canvas>
    
    <div class="controls">
        <button id="startBtn" onclick="startTest()">▶ Старт</button>
        <button id="stopBtn" onclick="stopTest()" disabled>⏹ Стоп</button>
    </div>

    <div class="human-readable" id="humanResult">
        Нажмите «Старт»...
    </div>

    <details>
        <summary>Показать JSON</summary>
        <pre id="jsonResult">Ожидание...</pre>
    </details>

    <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const humanResult = document.getElementById('humanResult');
        const jsonResult = document.getElementById('jsonResult');
        let intervalId = null;

        async function startTest() {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
                video.srcObject = stream;
                document.getElementById('startBtn').disabled = true;
                document.getElementById('stopBtn').disabled = false;
                
                video.onloadedmetadata = () => {
                    canvas.width = 640;
                    canvas.height = 480;
                };

                intervalId = setInterval(captureAndSend, 1500);
                humanResult.innerHTML = "🔄 Анализирую...";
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
            humanResult.innerHTML = "⏹ Остановлено.";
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
                    const text = await resp.text();
                    
                    try {
                        const data = JSON.parse(text);
                        let humanText = "";
                        
                        if (data.cube.detected) {
                            humanText += `🟦 <b>Кубик найден!</b> (ID: <span>${data.cube.ids.join(', ')}</span>)<br>`;
                        } else {
                            humanText += `❌ Кубик не вижу.<br>`;
                        }

                        if (data.edge.detected) {
                            humanText += `⚠️ <b class="warn">ОПАСНО! Вижу угол стола!</b><br>`;
                        } else {
                            humanText += `✅ Угол стола далеко.<br>`;
                        }

                        humanResult.innerHTML = humanText;
                        jsonResult.textContent = JSON.stringify(data, null, 2);

                    } catch (e) {
                        humanResult.innerHTML = `<span class="warn">Ошибка сервера:</span><br>${text.substring(0, 100)}...`;
                    }
                } catch (e) {
                    humanResult.innerHTML = `<span class="warn">Ошибка сети: ${e.message}</span>`;
                }
            }, 'image/jpeg', 0.7);
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML)

def find_table_corner(frame):
    """
    Умный алгоритм поиска угла стола (пересечения двух линий).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. Размытие для устранения шума
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 2. Выделение границ (Canny)
    edges = cv2.Canny(blurred, 50, 150)
    
    # 3. Поиск прямых линий (Хаф)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=100, maxLineGap=20)
    
    if lines is None:
        return False

    # Ищем две линии: одну примерно горизонтальную, другую примерно вертикальную
    horiz_line = None
    vert_line = None
    
    for line in lines:
        line = line.flatten()
        if len(line) >= 4:
            x1, y1, x2, y2 = line[0], line[1], line[2], line[3]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            
            # Горизонтальная линия (угол близок к 0 или 180)
            if abs(angle) < 20 or abs(angle) > 160:
                horiz_line = (x1, y1, x2, y2)
            # Вертикальная линия (угол близок к 90 или -90)
            elif abs(abs(angle) - 90) < 20:
                vert_line = (x1, y1, x2, y2)
                
    # Если нашли и горизонтальную, и вертикальную -> значит видим угол
    if horiz_line is not None and vert_line is not None:
        # Проверяем, что этот угол находится в нижней половине экрана (близко к роботу)
        # Берем среднюю точку между линиями
        mid_y = (horiz_line[1] + vert_line[1]) / 2
        if mid_y > frame.shape[0] * 0.4: # Если угол в нижней части кадра
            return True
            
    return False

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        file = request.files.get('image')
        if not file:
            return jsonify({"error": "No image"}), 400
        
        np_arr = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        result = {
            "cube": {"detected": False, "ids": []},
            "edge": {"detected": False}
        }

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # --- 1. Поиск Кубика ---
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:
            ids_list = ids.flatten().tolist()
            for marker_id in ids_list:
                if 0 <= marker_id <= 5:
                    result["cube"]["detected"] = True
                    if marker_id not in result["cube"]["ids"]:
                        result["cube"]["ids"].append(marker_id)

        # --- 2. Поиск Края стола (Угла) ---
        result["edge"]["detected"] = find_table_corner(frame)

        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
