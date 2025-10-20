import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 1. Создаём простой датасет: месяц (1–12) и количество рабочих
np.random.seed(0)
месяцы = np.arange(1, 13)
рабочие = 50 + 10 * np.sin(2 * np.pi * месяцы / 12) + np.random.normal(0, 3, 12)
рабочие = np.round(рабочие).astype(int)

# Собираем в таблицу
df = pd.DataFrame({
    'Месяц': месяцы,
    'Количество_рабочих': рабочие
})

print("Датасет:")
print(df)

# 2. Подготовка данных для модели
X = df[['Месяц']]          # Признак
y = df['Количество_рабочих']  # Цель

# 3. Обучаем простую линейную регрессию
модель = LinearRegression()
модель.fit(X, y)

# 4. Прогноз на все месяцы (для визуализации)
y_pred = модель.predict(X)

# 5. Выводим прогноз и график
print("\nПрогноз (линейная модель):")
for м, факт, прогноз in zip(месяцы, y, y_pred):
    print(f"Месяц {м}: факт = {факт}, прогноз = {прогноз:.1f}")

# 6. График
plt.figure(figsize=(8, 4))
plt.scatter(X, y, color='blue', label='Факт')
plt.plot(X, y_pred, color='red', label='Прогноз (линейная регрессия)')
plt.xlabel('Месяц')
plt.ylabel('Количество рабочих')
plt.title('Прогноз численности персонала')
plt.legend()
plt.grid(True)
plt.show()