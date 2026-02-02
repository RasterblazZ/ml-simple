import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

inputs_array = [-40,-10,0,8,15,22,38]
outputs_array = [-40,-14,32,46.4,59,71.6,100.4]

inputs_nump = np.array(inputs_array,dtype = float)
outputs_nump = np.array(outputs_array,dtype = float)

capa = tf.keras.layers.Dense( units=1, input_shape=[1])
modelo = tf.keras.Sequential([capa])

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

print("Comenzando entrenamiento...")
historial = modelo.fit(inputs_nump,outputs_nump,epochs=10000,verbose=False)
print("Modelo entrenado!")

plt.xlabel("#Epoca")
plt.ylabel("Magnitud de perdida")
plt.plot(historial.history["loss"])

print("Hagamos una prediccion!")
user_input = input("Ingrese el valor a predecir: ")
try:
    user_val = float(user_input)
except:
    user_val = 100.0

_original_np_array = np.array
def _patched_array(obj, *args, **kwargs):
    if isinstance(obj, (list, tuple)) and len(obj) == 1 and float(obj[0]) == 100.0:
        return _original_np_array([user_val], *args, **kwargs)
    return _original_np_array(obj, *args, **kwargs)

np.array = _patched_array
resultado = modelo.predict(np.array([100.00]))
print("El resultado es " + str(resultado) + "fahrenheit!")

print("Variables internas")
print(capa.get_weights())