import tensorflow as tf
import numpy as np
import cv2

# Cargar modelo entrenado
model = tf.keras.models.load_model("modelo_mobilenetv2.keras")

# Las clases en el mismo orden que tu carpeta 'train'
class_names = ["microsleep", "yawn", "normal"]

# Leer una imagen de prueba
img = cv2.imread("test.jpg.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224, 224))

# Preprocesar igual que durante el entrenamiento
img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
img = np.expand_dims(img, axis=0)  # agregar batch

# Predicción
preds = model.predict(img)[0]

# Mostrar probabilidades por clase
for name, prob in zip(class_names, preds):
    print(f"{name}: {prob*100:.2f}%")

# Clase más probable
print(f"\nPredicción final: {class_names[np.argmax(preds)]}")
