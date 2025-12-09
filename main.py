import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Data
data = pd.DataFrame({
    'Jam_Belajar': [1, 2, 3, 4, 5],
    'Nilai_Ujian': [50, 60, 65, 70, 75]
})

# Model
model = LinearRegression()
model.fit(data[['Jam_Belajar']], data['Nilai_Ujian'])

# Prediksi nilai jika belajar 6 jam
prediksi = model.predict([[6]])
print(f'Prediksi nilai ujian jika belajar 6 jam: {prediksi[0]:.2f}')

# Visualisasi
plt.scatter(data['Jam_Belajar'], data['Nilai_Ujian'], color='blue')
plt.plot(data['Jam_Belajar'], model.predict(data[['Jam_Belajar']]), color='red')
plt.xlabel('Jam Belajar')
plt.ylabel('Nilai Ujian')
plt.title('Regresi Linier')
plt.show()

# output
# Prediksi nilai ujian jika belajar 6 jam: 82.00
