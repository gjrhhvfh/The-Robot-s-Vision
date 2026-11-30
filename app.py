import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# --- Инициализация ArUco ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

# HTML с красивым выводом на русском + JSON
HTML = '''
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Зрение робота (Render)</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #121212; color: #e0e0e0; text-align: center; padding: 10px; margin: 0; }
        video { width: 100%; max-width: 400px; border-radius: 12px; border: 2px solid #333; background: #000; }
        canvas { display: none; }
        .controls { margin: 15px 0; }
        button { padding: 12px 24px; font-size: 16px; margin: 0 5px; border: none; border-radius: 8px; cursor: pointer; font-weight: bold; transition: 0.2s; }
        #startBtn { background: #00c853; color: white; }
        #startBtn:disabled { background: #555; cursor: not-allowed; }
        #stopBtn { background: #d50000; color: white; }
        #stopBtn:disabled { background: #555; cursor: not-allowed; }
        
        .human-readable { 
            background: #1e1e1e; border: 1px solid #333; border-radius: 10px; 
            padding: 15px; margin: 15px auto; max-width: 400px; text-align: left; 
            font-size: 16px; line-height: 1.5;
        }
        .human-readable span { color: #00e676; font-weight: bold; }
        .human-readable .warn { color: #ff5252; }
        
        details { background: #111; border-radius: 8px; padding: 10px; margin: 10px auto; max-width: 400px; text-align: left; border: 1px solid #333; }
        summary { cursor: pointer; color: #888; font-size: 14px; user-select: none; }
        pre { margin: 10px 0 0 0; font-size: 12px; color: #a5d6a7; overflow-x: auto; }
    </style>
</head>
<body>
    <h3>🤖 Тест зрения робота</h3>
    <video id="video" autoplay playsinline muted></video>
    <canvas id="canvas"></canvas>
    
    <div class="controls">
        <button id="startBtn" onclick="startTest()">▶ Старт</button>
        <button id="stopBtn" onclick="stopTest()" disabled>⏹ Стоп</button>
    </div>

    <div class="human-readable" id="humanResult">
        Нажмите «Старт», чтобы робот начал видеть.
    </div>

    <details>
        <summary>Показать JSON (сырые данные)</summary>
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
                humanResult.innerHTML = "🔄 Анализирую кадры...";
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
            humanResult.innerHTML = "⏹ Тест остановлен.";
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
                        
                        // --- Вывод на русском ---
                        let humanText = "";
                        
                        if (data.cube && data.cube.detected) {
                            humanText += `🟦 <b>Кубик найден!</b> (Маркеры: <span>${data.cube.ids.join(', ')}</span>)<br>`;
                        } else {
                            humanText += `❌ Кубик не вижу.<br>`;
                        }

                        if (data.edge && data.edge.near_edge) {
                            humanText += `⚠️ <b class="warn">ОПАСНО! Близко к краю стола!</b><br>`;
                        } else {
                            humanText += `✅ Край стола далеко.<br>`;
                        }

                        humanText += `<br><small style="color:#888">Распознавание рук и объектов отключено на Render (мало памяти).</small>`;
                        
                        humanResult.innerHTML = humanText;
                        jsonResult.textContent = JSON.stringify(data, null, 2);

                    } catch (e) {
                        humanResult.innerHTML = `<span class="warn">Ошибка сервера (HTML вместо JSON):</span><br>${text.substring(0, 150)}...`;
                        jsonResult.textContent = text;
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

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        file = request.files.get('image')
        if not file:
            return jsonify({"error": "Нет файла изображения"}), 400
        
        np_arr = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Битое изображение"}), 400

        result = {
            "cube": {"detected": False, "ids": []},
            "edge": {"near_edge": False}
        }

        # Переводим в ч/б
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # --- 1. Поиск ArUco (Кубик) ---
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:
            result["cube"]["detected"] = True
            result["cube"]["ids"] = ids.flatten().tolist()

        # --- 2. Поиск края стола ---
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=150, maxLineGap=20)
        
        if lines is not None:
            for line in lines:
                line = line.flatten()
                if len(line) >= 4:
                    x1, y1, x2, y2 = line[0], line[1], line[2], line[3]
                    # Ищем горизонтальные линии в нижней трети кадра
                    if abs(y2 - y1) < 15 and y1 > frame.shape[0] * 0.7:
                        result["edge"]["near_edge"] = True
                        break

        return jsonify(result)
    
    except Exception as e:
        # Если что-то упало, возвращаем текст ошибки в JSON
        return jsonify({"error": f"Внутренняя ошибка сервера: {str(e)}"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
