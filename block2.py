import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress, t

n_a, mean_a, std_a = 45, 88, 12
n_b, mean_b, std_b = 45, 62, 15
alpha = 0.05

df = n_a + n_b - 2
pooled_var = ((n_a - 1) * std_a ** 2 + (n_b - 1) * std_b ** 2) / df
pooled_std = np.sqrt(pooled_var)
difference = mean_a - mean_b
standard_error = pooled_std * np.sqrt(1 / n_a + 1 / n_b)
t_stat = difference / standard_error
p_value = 2 * t.sf(abs(t_stat), df)
cohen_d = difference / pooled_std

print("A/B тест: 4 і 16 потоків")
print(f"Середні затримки A і B: {mean_a} мс і {mean_b} мс")
print(f"Різниця A − B = {difference} мс")
print(f"Ступені свободи = {df}")
print(f"t = {t_stat:.4f}")
print(f"p-value = {p_value:.3e}")
print(f"d Коена = {cohen_d:.4f}")

if p_value < alpha:
    print("Різниця середніх затримок статистично значуща.")
else:
    print("Даних недостатньо, щоб визнати різницю середніх статистично значущою.")

rng = np.random.default_rng(42)
connections = np.arange(10, 451, 10)
noise = rng.normal(0, 8, size=len(connections))
latency = 40 + 0.15 * connections + noise

regression = linregress(connections, latency)
r = regression.rvalue
r_squared = r ** 2
predicted = regression.intercept + regression.slope * connections

print("\nРегресія за змодельованими даними")
print(f"Кількість пар = {len(connections)}")
print(f"r = {r:.4f}")
print(f"R² = {r_squared:.4f}")
print(f"Пряма: Y = {regression.intercept:.4f} + {regression.slope:.4f} * X")

plt.scatter(connections, latency, label="Змодельовані затримки")
plt.plot(connections, predicted, color="red", label="Регресійна пряма")
plt.title("Залежність затримки від кількості з’єднань")
plt.xlabel("Кількість з’єднань")
plt.ylabel("Затримка, мс")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()