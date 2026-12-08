import time
import matplotlib.pyplot as plt

def count_sp_naive(a: int, b: int, c: int, k = 500) -> int:
    if k == 1:
        y_set = [0]
    else:
        y_set = {int(i * (b - 1) / (k - 1)) for i in range(k)}
    count = 0
    target_c = c % b

    for y in y_set:
        val = 1
        for _ in range(y):
            val = (val * a) % b
        if val == target_c:
            count += 1
    return count


def count_sp_fastpow(a: int, b: int, c: int, k=500) -> int:
    if k == 1:
        y_set = [0]
    else:
        y_set = {int(i * (b - 1) / (k - 1)) for i in range(k)}
    count = 0
    target_c = c % b

    for y in y_set:
        val = pow(a, y, b)
        if val == target_c:
            count += 1
    return count


def count_sp_iter(a: int, b: int, c: int, k=500) -> int:
    if k == 1:
        y_set = {0}
    else:
        y_set = {int(i * (b - 1) / (k - 1)) for i in range(k)}
    count = 0
    target_c = c % b

    rem = 1 % b
    for y in range(b):
        if y in y_set and rem == target_c:
            count += 1
        rem = (rem * a) % b
    return count


def count_naive(a: int, b: int, c: int) -> int:
    count = 0
    target_c = c % b
    for y in range(b):
        val = 1
        for _ in range(y):
            val = (val * a) % b
        if val == target_c:
            count += 1
    return count

def count_fastpow(a: int, b: int, c: int) -> int:
    count = 0
    target_c = c % b
    for y in range(b):
        if pow(a, y, b) == target_c:
            count += 1
    return count

def count_iter(a: int, b: int, c: int) -> int:
    count = 0
    target_c = c % b
    rem = 1 % b
    for y in range(b):
        if rem == target_c:
            count += 1
        rem = (rem * a) % b
    return count


test_cases = [
    (2, 74, 2),
    (2, 73, 2),
    (3, 11, 1),
    (0, 7, 0),
    (0, 7, 1)
]

for a, b, c in test_cases:
    res_naive = count_naive(a, b, c)
    res_fast = count_fastpow(a, b, c)
    res_iter = count_iter(a, b, c)
    print(f"a={a}, b={b}, c={c} | Naive: {res_naive}, Fast: {res_fast}, Iter: {res_iter}")

def calc_kappa(a: int, b: int) -> float:
    counts = [count_iter(a, b, c) for c in range(b)]
    kappa_max = 0.0

    for c in range(b):
        N = counts[c]
        if N == 0:
            continue
        c_next = (c + 1) % b
        delta_N = abs(counts[c_next] - N)
        delta_c = 1

        kappa = (delta_N / N) / (delta_c / c if c != 0 else 1)
        if kappa > kappa_max:
            kappa_max = kappa
    return kappa_max

b_list = [10, 50, 100, 200, 500]
kappas = [calc_kappa(2, b) for b in b_list]

print("b:", b_list)
print("kappa_c:", kappas)

b_values = [100, 300, 1000, 3000, 10000]
a = 2
c = 1

time_naive = []
time_fast = []
time_iter = []

for b in b_values:
    start = time.time()
    count_naive(a, b, c)
    time_naive.append(time.time() - start)

    start = time.time()
    count_fastpow(a, b, c)
    time_fast.append(time.time() - start)

    start = time.time()
    count_iter(a, b, c)
    time_iter.append(time.time() - start)

plt.figure(figsize=(8, 6))
plt.loglog(b_values, time_naive, marker='o', label='count_naive O(b^2)')
plt.loglog(b_values, time_fast, marker='s', label='count_fastpow O(b log b)')
plt.loglog(b_values, time_iter, marker='^', label='count_iter O(b)')

plt.xlabel('Значение b (лог. масштаб)')
plt.ylabel('Время выполнения, сек (лог. масштаб)')
plt.title('Замеры времени для полного диапазона')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()


plt.figure(figsize=(8, 6))
plt.plot(b_list, kappas, marker='o', color='purple', label=r'$\kappa_{lab}(b)$')
plt.xlabel('Значение модуля b')
plt.ylabel(r'Оценка чувствительности $\kappa_c$')
plt.title('Чувствительность при изменении параметра c')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()