import os
import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify, render_template_string
from ultralytics import YOLO
import urllib.request

app = Flask(__name__)

# --- 1. ArUco (Кубик) ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
aruco_params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

# --- 2. Нейросеть YOLOv8n (ONNX) ---
# Скачиваем модель, если её нет, и конвертируем в ONNX
MODEL_PATH = "yolov8n.onnx"
if not os.path.exists(MODEL_PATH):
    print("Скачивание YOLOv8n и экспорт в ONNX...")
    model = YOLO("yolov8n.pt") # Скачает .pt
    model.export(format="onnx") # Создаст yolov8n.onnx
    print("Модель готова!")

# Запускаем через ONNX Runtime (очень мало памяти)
session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Классы COCO (80 штук). 0 - человек. Остальное - предметы.
# Мы можем использовать эти классы для фильтрации.
COCO_CLASSES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']

HTML = '''
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Зрение робота v10 (ИИ)</title>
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
    <h3>🤖 Тест зрения v10 (ИИ)</h3>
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
                        if (data.wall.detected) humanText += `🧱 <b class="warn">СТЕНА / ПРЕПЯТСТВИЕ!</b><br>`;
                        if (data.body.detected) humanText += `🦵 <b>Часть тела (Человек)!</b><br>`;
                        if (data.objects.length > 0) humanText += `📦 Предметы: <span>${data.objects.map(o => o.class).join(', ')}</span><br>`;
                        if (humanText === "") humanText = "Ничего не вижу.";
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

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Функция для подготовки изображения к YOLO"""
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img

def detect_table_edge(frame):
    """Край стола (традиционное зрение)"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=300, maxLineGap=5)
    if lines is None: return False
    h, w = frame.shape[:2]
    for line in lines:
        line = line.flatten()
        if len(line) < 4: continue
        x1, y1, x2, y2 = line[0], line[1], line[2], line[3]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 5 and y1 > h * 0.65 and y2 > h * 0.65:
            return True
    return False

@app.route('/')
def index():
    return render_template_string(HTML)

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

        # --- 1. Кубик (ArUco) ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:
            for marker_id in ids.flatten().tolist():
                if marker_id == 55:
                    result["cube"]["detected"] = True
                    result["cube"]["ids"].append(55)

        # --- 2. Край стола (Традиционное) ---
        if detect_table_edge(frame):
            result["edge"]["detected"] = True

        # --- 3. YOLOv8n (Нейросеть на ONNX) ---
        # Подготовка изображения
        img = letterbox(frame, (640, 640))[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        img = np.ascontiguousarray(img)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        # Инференс
        outputs = session.run([output_name], {input_name: img})[0]

        # Парсинг результатов YOLO (упрощенный)
        # outputs имеет форму [1, 84, 8400] (для 80 классов)
        outputs = np.squeeze(outputs).T
        scores = np.max(outputs[:, 4:], axis=1)
        classes = np.argmax(outputs[:, 4:], axis=1)
        
        # Фильтр по уверенности
        conf_threshold = 0.4
        valid_detections = outputs[scores > conf_threshold]
        valid_scores = scores[scores > conf_threshold]
        valid_classes = classes[scores > conf_threshold]

        h, w = frame.shape[:2]
        
        for i in range(len(valid_detections)):
            box = valid_detections[i][:4]
            score = valid_scores[i]
            cls_id = valid_classes[i]
            cls_name = COCO_CLASSES[cls_id]
            
            # Пересчет координат (упрощенно, без letterbox-математики для краткости)
            # В реальности тут нужна более сложная математика, но для теста сойдет
            x_center, y_center, width, height = box
            x1 = int((x_center - width/2) * w / 640)
            y1 = int((y_center - height/2) * h / 640)
            w_box = int(width * w / 640)
            h_box = int(height * h / 640)

            # Логика:
            # Если это человек (person) -> часть тела
            if cls_name == 'person':
                result["body"]["detected"] = True
            # Если это крупный объект (занимает > 20% экрана) -> стена
            elif w_box * h_box > (w * h * 0.2):
                result["wall"]["detected"] = True
            # Остальные предметы
            else:
                result["objects"].append({
                    "class": cls_name,
                    "confidence": round(float(score), 2),
                    "x": x1, "y": y1, "w": w_box, "h": h_box
                })

        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
