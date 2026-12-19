from pathlib import Path
import os
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# Вариант 22, функция № 2 из 20
def f(x1, x2):
    return np.cos(x1 + x2)


# 1) создание таблицы
x1_values = np.linspace(-3, 3, 21).round(1)
x2_values = np.linspace(-3, 3, 21).round(1)

X1, X2 = np.meshgrid(x1_values, x2_values)
df = pd.DataFrame({
    "x1": X1.ravel(),
    "x2": X2.ravel(),
})
df["y"] = f(df["x1"], df["x2"])

df.to_csv("data.csv", index=False)
print(f"Файл data.csv создан, строк: {len(df)}")


# 2) Чтение файла и графики y(x1) при x2 = const и y(x2) при x1 = const
data = pd.read_csv("data.csv")

X2_CONST = 0.0
X1_CONST = 0.6

# y(x1), x2 = const
slice_x1 = data[np.isclose(data["x2"], X2_CONST)]
plt.figure("y(x1)", figsize=(8, 5))
plt.plot(slice_x1["x1"], slice_x1["y"], "o-", color="tab:blue", markersize=5)
plt.title(f"y(x1) при x2 = {X2_CONST}")
plt.xlabel("x1")
plt.ylabel("y")
plt.grid(True)
plt.tight_layout()
plt.savefig("plot_y_x1.png", dpi=150)

# y(x2), x1 = const
slice_x2 = data[np.isclose(data["x1"], X1_CONST)]
plt.figure("y(x2)", figsize=(8, 5))
plt.plot(slice_x2["x2"], slice_x2["y"], "o-", color="tab:red", markersize=5)
plt.title(f"y(x2) при x1 = {X1_CONST}")
plt.xlabel("x2")
plt.ylabel("y")
plt.grid(True)
plt.tight_layout()
plt.savefig("plot_y_x2.png", dpi=150)


# 3) Среднее, минимум и максимум для каждого столбца
print("\nСтатистика по столбцам:")
for col in ["x1", "x2", "y"]:
    print(f"{col}: среднее = {data[col].mean():.4f}, "
          f"минимум = {data[col].min():.4f}, "
          f"максимум = {data[col].max():.4f}")


# 4) Сохранение строк, для которых x1 < mean(x1) ИЛИ x2 < mean(x2)
mean_x1 = round(data["x1"].mean(), 12)
mean_x2 = round(data["x2"].mean(), 12)

filtered = data[(data["x1"] < mean_x1) | (data["x2"] < mean_x2)]
filtered.to_csv("filtered.csv", index=False)
print(f"\nВ filtered.csv сохранено строк: {len(filtered)} из {len(data)}")


# 5. 3D график y(x1, x2)
fig = plt.figure("3D график y(x1, x2)", figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_trisurf(data["x1"], data["x2"], data["y"],
                       cmap="viridis", edgecolor="none")
fig.colorbar(surf, ax=ax, shrink=0.6, label="y")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("y")
ax.set_title("y = cos(x1 + x2)")
fig.savefig("plot_3d.png", dpi=150)

plt.show()
