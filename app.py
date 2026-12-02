import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from rtmlib import Body

app = Flask(__name__)

# --- Инициализация ArUco ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
aruco_params = cv2.aruco.DetectorParameters()
aruco_params.minMarkerPerimeterRate = 0.05
aruco_params.maxMarkerPerimeterRate = 4.0
aruco_params.polygonalApproxAccuracyRate = 0.05
aruco_params.errorCorrectionRate = 0.6
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

# --- Инициализация rtmlib ---
print("Загрузка rtmlib...")
body_estimator = Body(mode='lightweight', backend='onnxruntime', device='cpu')
print("rtmlib загружен!")

HTML = '''
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Зрение робота v9</title>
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
    <h3>🤖 Тест зрения v9</h3>
    <video id="video" autoplay playsinline muted></video>
    <canvas id="canvas"></canvas>
    
    <div class="controls">
        <button id="startBtn" onclick="startTest()">▶ Старт</button>
        <button id="stopBtn" onclick="stopTest()" disabled>⏹ Стоп</button>
    </div>

    <div class="human-readable" id="humanResult">Нажмите «Старт»...</div>
    <details><summary>Показать JSON</summary><pre id="jsonResult">Ожидание...</pre></details>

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
                video.onloadedmetadata = () => { canvas.width = 640; canvas.height = 480; };
                intervalId = setInterval(captureAndSend, 1500);
                humanResult.innerHTML = "🔄 Анализирую...";
            } catch (e) { alert('Ошибка камеры: ' + e.message); }
        }

        function stopTest() {
            if (intervalId) clearInterval(intervalId);
            if (video.srcObject) { video.srcObject.getTracks().forEach(t => t.stop()); video.srcObject = null; }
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
                        if (data.cube.detected) humanText += `🟦 <b>Кубик!</b><br>`;
                        if (data.edge.detected) humanText += `⚠️ <b class="warn">КРАЙ СТОЛА!</b><br>`;
                        if (data.body.detected) humanText += `🦵 <b>Человек/часть тела!</b><br>`;
                        if (data.wall.detected) humanText += `🧱 <b class="warn">СТЕНА / ПРЕПЯТСТВИЕ!</b><br>`;
                        if (data.objects.length > 0) humanText += `📦 Объектов: <span>${data.objects.length}</span><br>`;
                        
                        if (humanText === "") humanText = "✅ Путь свободен.";
                        humanResult.innerHTML = humanText;
                        jsonResult.textContent = JSON.stringify(data, null, 2);
                    } catch (e) { humanResult.innerHTML = `<span class="warn">Ошибка сервера</span>`; }
                } catch (e) { humanResult.innerHTML = `<span class="warn">Ошибка сети</span>`; }
            }, 'image/jpeg', 0.7);
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML)

def detect_table_edge(frame):
    """Улучшенный поиск края: ищем непрерывную линию, пересекающую центр."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    # Ищем длинные линии
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=250, maxLineGap=15)
    if lines is None:
        return False

    h, w = frame.shape[:2]
    center_x = w // 2
    
    for line in lines:
        line = line.flatten()
        if len(line) < 4: continue
        x1, y1, x2, y2 = line[0], line[1], line[2], line[3]
        
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        
        # Линия почти горизонтальная (до 10 градусов)
        if abs(angle) < 10:
            # Линия в нижней части
            if y1 > h * 0.45 and y2 > h * 0.45:
                # Проверяем, пересекает ли она центральную ось (робот едет прямо)
                # Если линия проходит через X-центр кадра, значит край прямо по курсу
                if min(x1, x2) < center_x < max(x1, x2):
                    return True
                
    return False

def detect_wall(frame):
    """Эвристика стены: если нижняя треть кадра слишком 'шумная' (нет пола)."""
    h, w = frame.shape[:2]
    # Берем нижнюю треть кадра (где должен быть пол/стол)
    bottom_region = frame[int(h*0.7):h, :]
    
    gray = cv2.cvtColor(bottom_region, cv2.COLOR_BGR2GRAY)
    
    # Считаем количество границ (Canny) на единицу площади
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.count_nonzero(edges) / edges.size
    
    # Если границ слишком много (больше 8%), значит там нет ровного пола, а есть стена или крупный объект
    if edge_density > 0.08:
        return True
    return False

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        file = request.files.get('image')
        if not file: return jsonify({"error": "No image"}), 400
        np_arr = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None: return jsonify({"error": "Invalid image"}), 400

        result = {
            "cube": {"detected": False},
            "edge": {"detected": False},
            "body": {"detected": False},
            "wall": {"detected": False},
            "objects": []
        }

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Кубик (ID 55)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and 55 in ids.flatten().tolist():
            result["cube"]["detected"] = True

        # 2. Край стола
        result["edge"]["detected"] = detect_table_edge(frame)

        # 3. Части тела (rtmlib)
        try:
            keypoints, scores = body_estimator(frame)
            if keypoints is not None and len(keypoints) > 0:
                # Проверяем уверенность и наличие ключевых точек (например, носа или коленей)
                # Индексы точек в COCO: 0 - нос, 13-14 - колени, 15-16 - ступни
                if scores.max() > 0.4: 
                    # Если видим нос или ноги -> это точно человек, а не тень
                    nose_score = scores[0][0] if len(scores[0]) > 0 else 0
                    knee_score = scores[0][13] if len(scores[0]) > 13 else 0
                    if nose_score > 0.3 or knee_score > 0.3:
                        result["body"]["detected"] = True
        except Exception as e:
            print(f"rtmlib error: {e}")

        # 4. Стена/препятствие
        result["wall"]["detected"] = detect_wall(frame)

        # 5. Объекты
        edges = cv2.Canny(gray, 30, 100)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 2000: 
                x, y, w, h = cv2.boundingRect(cnt)
                result["objects"].append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
