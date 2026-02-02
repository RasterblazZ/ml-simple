import tensorflow as tf
import numpy as np
import os
import matplotlib.pyplot as plt

os.makedirs("trainings", exist_ok=True)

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
historial = modelo.fit(inputs_nump,outputs_nump,epochs=1000,verbose=False)
print("Modelo entrenado!")

plt.xlabel("#Epoca")
plt.ylabel("Magnitud de perdida")
plt.plot(historial.history["loss"])
plt.savefig("trainings/loss.png")
# plt.show()

print("Variables internas")
print(capa.get_weights())

modelo.save("celsius_fahrenheit_model.keras")
print("Modelo guardado en disco")