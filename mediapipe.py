import cv2
import tensorflow as tf
import numpy as np
import mediapipe as mp

# ================== CONFIG ==================
MODEL_PATH = "modelo_mobilenetv2.keras"
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ["microsleep", "yawn", "neutral"]

# ================== CARGAR MODELO ==================
print("Cargando modelo...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Modelo cargado correctamente.")

policy = tf.keras.mixed_precision.global_policy()
print(f"Política activa: {policy.name}")

# ================== MEDIAPIPE CONFIG ==================
mp_face = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# ================== CAPTURA DE CÁMARA ==================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ No se pudo acceder a la cámara.")
    exit()

print("🎥 Presioná 'q' para salir.")

with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error leyendo la cámara.")
            break

        # Convertir a RGB para MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)

        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                h, w, c = frame.shape
                x, y, bw, bh = int(bboxC.xmin * w), int(bboxC.ymin * h), \
                               int(bboxC.width * w), int(bboxC.height * h)

                # Recortar la cara detectada
                face_img = frame[y:y+bh, x:x+bw]
                if face_img.size == 0:
                    continue

                face_resized = cv2.resize(face_img, IMAGE_SIZE)
                face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                face_norm = face_rgb.astype(np.float32) / 255.0
                face_input = np.expand_dims(face_norm, axis=0)

                # Predicción
                preds = model.predict(face_input, verbose=0)[0]
                pred_idx = np.argmax(preds)
                confidence = preds[pred_idx]

                # Etiqueta
                label = f"{CLASS_NAMES[pred_idx]} ({confidence*100:.1f}%)"
                color = (0, 255, 0) if pred_idx == 2 else (0, 0, 255)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

                # Dibujar bounding box
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
        else:
            cv2.putText(frame, "No se detecta rostro", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2, cv2.LINE_AA)

        cv2.imshow("Detección de expresiones", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
