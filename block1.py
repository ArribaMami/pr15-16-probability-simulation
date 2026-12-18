from scipy.stats import chi2, norm

n = 200
mean = 112.5
std = 21.4
alpha = 0.05
edges = [60, 75, 90, 105, 120, 135, 150, 165, 180]
observed = [8, 22, 44, 52, 40, 20, 10, 4]


def print_test(observed, expected):
    statistic = 0
    for actual, theory in zip(observed, expected):
        statistic += (actual - theory) ** 2 / theory

    df = len(observed) - 1 - 2
    critical = chi2.ppf(1 - alpha, df)
    p_value = chi2.sf(statistic, df)

    print(f"Ступені свободи = {df}")
    print(f"Статистика хі-квадрат = {statistic:.4f}")
    print(f"Критичне значення = {critical:.4f}")
    print(f"p-value = {p_value:.4f}")

    if p_value < alpha:
        print("Відхиляємо гіпотезу про нормальний розподіл.")
    else:
        print("Немає підстав відхиляти гіпотезу про нормальний розподіл.")


expected = []
print("Розрахунок за інтервалами з методички")
print("Межі, мс | Спостережено | Імовірність | Очікувано")

for i in range(len(observed)):
    left = edges[i]
    right = edges[i + 1]
    p = norm.cdf(right, loc=mean, scale=std) - norm.cdf(left, loc=mean, scale=std)
    expected.append(n * p)
    print(f"{left:3}–{right:3}  | {observed[i]:12} | {p:11.5f} | {expected[i]:9.4f}")

print(f"Сума очікуваних частот = {sum(expected):.4f}")
print_test(observed, expected)

print("\nПеревірка з урахуванням хвостів і об'єднанням останніх інтервалів")
merged_observed = observed[:-2] + [observed[-2] + observed[-1]]
merged_expected = expected[:-2] + [expected[-2] + expected[-1]]
merged_expected[0] += n * norm.cdf(edges[0], loc=mean, scale=std)
merged_expected[-1] += n * norm.sf(edges[-1], loc=mean, scale=std)

print(f"Сума очікуваних частот = {sum(merged_expected):.4f}")
print_test(merged_observed, merged_expected)