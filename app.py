import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from rtmlib import Body

app = Flask(__name__)

# --- 1. ArUco (Кубик) ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
aruco_params = cv2.aruco.DetectorParameters()
aruco_params.minMarkerPerimeterRate = 0.05
aruco_params.maxMarkerPerimeterRate = 4.0
aruco_params.polygonalApproxAccuracyRate = 0.05
aruco_params.errorCorrectionRate = 0.6
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

# --- 2. rtmlib (Части тела) ---
print("Загрузка модели rtmlib...")
body_estimator = Body(mode='lightweight', backend='onnxruntime', device='cpu')
print("Модель загружена!")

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
                        if (data.cube.detected) humanText += `🟦 <b>Кубик!</b> (ID: <span>${data.cube.ids.join(', ')}</span>)<br>`;
                        else humanText += `❌ Кубик не вижу.<br>`;
                        
                        if (data.edge.detected) humanText += `⚠️ <b class="warn">КРАЙ СТОЛА!</b><br>`;
                        else humanText += `✅ Край далеко.<br>`;
                        
                        if (data.wall.detected) humanText += `🧱 <b class="warn">СТЕНА / ПРЕПЯТСТВИЕ!</b><br>`;
                        else humanText += `✅ Путь свободен.<br>`;

                        if (data.body.detected) humanText += `🦵 <b>Часть тела!</b><br>`;
                        else humanText += `❌ Человека не вижу.<br>`;
                        
                        if (data.objects.length > 0) humanText += `📦 Других объектов: <span>${data.objects.length}</span><br>`;
                        
                        humanResult.innerHTML = humanText;
                        jsonResult.textContent = JSON.stringify(data, null, 2);
                    } catch (e) { humanResult.innerHTML = `<span class="warn">Ошибка сервера:</span> ${text.substring(0, 100)}...`; }
                } catch (e) { humanResult.innerHTML = `<span class="warn">Ошибка сети: ${e.message}</span>`; }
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
    """Ищет край стола: только идеально горизонтальная линия в нижней трети."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    # Ищем длинные линии
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=300, maxLineGap=5)
    if lines is None:
        return False

    h, w = frame.shape[:2]
    
    for line in lines:
        line = line.flatten()
        if len(line) < 4: continue
        x1, y1, x2, y2 = line[0], line[1], line[2], line[3]
        
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        
        # Наклон не более 5 градусов (почти идеальная горизонталь)
        if abs(angle) < 5:
            # Линия находится в нижней трети экрана
            if y1 > h * 0.65 and y2 > h * 0.65:
                return True
                
    return False

def detect_wall(frame):
    """Ищет сплошные крупные препятствия (стены, коробки)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Размытие для объединения текстур (чтобы обои не считались стеной)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    
    # Пороговая обработка (ищем темные/светлые сплошные пятна)
    # Используем адаптивный порог для разных условий освещения
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    # Находим контуры
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    h, w = frame.shape[:2]
    frame_area = h * w
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Если объект занимает больше 30% кадра — это стена или крупное препятствие
        if area > frame_area * 0.3:
            x, y, w_b, h_b = cv2.boundingRect(cnt)
            # Если объект уходит вверх (y близко к 0) или вниз, это точно стена
            if y < h * 0.2 or y + h_b > h * 0.8:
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
            "cube": {"detected": False, "ids": []},
            "edge": {"detected": False},
            "wall": {"detected": False},
            "body": {"detected": False},
            "objects": []
        }

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Кубик
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:
            for marker_id in ids.flatten().tolist():
                if marker_id == 55:
                    result["cube"]["detected"] = True
                    result["cube"]["ids"].append(55)

        # 2. Край стола
        if detect_table_edge(frame):
            result["edge"]["detected"] = True

        # 3. Стена/Препятствие
        if detect_wall(frame):
            result["wall"]["detected"] = True

        # 4. Части тела (rtmlib)
        try:
            keypoints, scores = body_estimator(frame)
            if keypoints is not None and len(keypoints) > 0:
                # Повышаем порог уверенности до 0.5, чтобы не ловить тени
                if scores.max() > 0.5:
                    result["body"]["detected"] = True
        except Exception as e:
            print(f"Ошибка rtmlib: {e}")

        # 5. Остальные объекты
        edges = cv2.Canny(gray, 30, 100)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 1000 < area < 15000: # Исключаем слишком мелкие и слишком крупные (стены)
                x, y, w, h = cv2.boundingRect(cnt)
                result["objects"].append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
