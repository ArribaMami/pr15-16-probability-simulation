import numpy as np
from scipy.stats import chi2, norm

n = 150
k = 8
alpha = 0.05
rng = np.random.default_rng(42)
latency = rng.normal(50, 8, n)

mean = np.mean(latency)
std = np.std(latency, ddof=1)
probabilities = np.linspace(0, 1, k + 1)
edges = norm.ppf(probabilities, loc=mean, scale=std)
observed, _ = np.histogram(latency, bins=edges)
expected = n / k

print(f"Змодельовано затримок = {n}")
print(f"Вибіркове середнє = {mean:.4f} мс")
print(f"Стандартне відхилення = {std:.4f} мс")
print("\nВід, мс | До, мс | Спостережено | Очікувано")

statistic = 0
for i in range(k):
    statistic += (observed[i] - expected) ** 2 / expected
    print(f"{edges[i]:7.2f} | {edges[i + 1]:6.2f} | {observed[i]:12d} | {expected:9.2f}")

df = k - 1 - 2
critical = chi2.ppf(1 - alpha, df)
p_value = chi2.sf(statistic, df)

print(f"\nСтупені свободи = {df}")
print(f"Статистика хі-квадрат = {statistic:.4f}")
print(f"Критичне значення = {critical:.4f}")
print(f"p-value = {p_value:.4f}")

if p_value < alpha:
    print("Відхиляємо гіпотезу про нормальний розподіл.")
else:
    print("Немає підстав відхиляти гіпотезу про нормальний розподіл.")