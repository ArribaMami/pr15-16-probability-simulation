import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm

n = 100
alpha = 0.05
rng = np.random.default_rng(42)

cpu = rng.uniform(20, 90, n)
requests = rng.uniform(5, 50, n)
noise = rng.normal(0, 4, n)
y = 10 + 0.5 * cpu + 1.2 * requests + noise

x = np.column_stack((cpu, requests))
x = sm.add_constant(x)
model = sm.OLS(y, x).fit()

b0, b1, b2 = model.params
predicted = model.fittedvalues
residuals = y - predicted

print(f"Кількість спостережень = {n}")
print(f"Прогноз часу = {b0:.4f} + {b1:.4f} * CPU + {b2:.4f} * Запити")
print(f"R² = {model.rsquared:.4f}")
print(f"Скориговане R² = {model.rsquared_adj:.4f}")

ss_model = model.ess
ss_residual = model.ssr
df_model = int(model.df_model)
df_residual = int(model.df_resid)
ms_model = ss_model / df_model
ms_residual = ss_residual / df_residual

print("\nДисперсійний аналіз (ANOVA)")
print("Джерело   | Сума квадратів | Ступені свободи | Середній квадрат")
print(f"Модель    | {ss_model:14.4f} | {df_model:15d} | {ms_model:17.4f}")
print(f"Залишки   | {ss_residual:14.4f} | {df_residual:15d} | {ms_residual:17.4f}")
print(f"Усього    | {model.centered_tss:14.4f} | {n - 1:15d} |")
print(f"F = {model.fvalue:.4f}")
print(f"p-value = {model.f_pvalue:.3e}")

if model.f_pvalue < alpha:
    print("Рівняння регресії статистично значуще.")
else:
    print("Рівняння регресії статистично незначуще на рівні 0.05.")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].scatter(predicted, y)
limits = [min(y.min(), predicted.min()), max(y.max(), predicted.max())]
axes[0].plot(limits, limits, "r--")
axes[0].set_title("Змодельований і прогнозований час")
axes[0].set_xlabel("Прогнозований час, мс")
axes[0].set_ylabel("Змодельований час, мс")
axes[0].grid(alpha=0.3)

axes[1].scatter(predicted, residuals)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_title("Залишки регресії")
axes[1].set_xlabel("Прогнозований час, мс")
axes[1].set_ylabel("Залишок, мс")
axes[1].grid(alpha=0.3)

fig.tight_layout()
plt.show()