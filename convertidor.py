import tensorflow as tf

print("TF:", tf.__version__)

model = tf.keras.models.load_model("modelo_mobilenetv2.keras", compile=False)

# 1) Intento "puro" (solo ops TFLite)
try:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite = conv.convert()
    open("modelo_float32.tflite", "wb").write(tflite)
    print("✅ modelo_float32.tflite")
except Exception as e:
    print("❌ BUILTINS falló:", e)
    print("➡️ Probando con SELECT_TF_OPS…")

    # 2) Fallback con SELECT_TF_OPS (OJO: sin imports extra)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    # (Opcional) estos flags ayudan con ciertos modelos
    conv.experimental_new_converter = True
    conv._experimental_lower_tensor_list_ops = True

    tflite = conv.convert()
    open("modelo_float32.tflite", "wb").write(tflite)
    print("✅ modelo_float32.tflite (SELECT_TF_OPS)")
    print("⚠️ En Android agrega: implementation 'org.tensorflow:tensorflow-lite-select-tf-ops:2.17.0'")

# 3) (Opcional) versión ligera con pesos FP16
try:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.target_spec.supported_types = [tf.float16]
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite = conv.convert()
    open("modelo_float16.tflite", "wb").write(tflite)
    print("✅ modelo_float16.tflite")
except Exception as e:
    print("ℹ️ FP16 no generado:", e)
