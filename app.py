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

def letterbox(img, new_shape=(640, 640), color
