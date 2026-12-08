import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

c, r = 0.37, 0.4
a, b = -2.0, 2.0

functions = {
    'f1': (lambda x: x, -2.0, -2.0, lambda x: abs(x - (-2.0))),
    'f2': (lambda x: -x, 2.0, -2.0, lambda x: abs(x - 2.0)),
    'f3': (lambda x: (x - c)**2, c, 0.0, lambda x: abs(x - c)),
    'f4': (lambda x: np.abs(x - c), c, 0.0, lambda x: abs(x - c)),
    'f5': (lambda x: (x - c)**4, c, 0.0, lambda x: abs(x - c)),
    'f6': (lambda x: (np.maximum(np.abs(x - c) - r, 0))**2, None, 0.0, lambda x: max(0, abs(x - c) - r))
}

def grid_accuracy(func, a, b, eps_x):
    n_pts = int(np.ceil((b - a) / (2 * eps_x))) + 1
    if n_pts > 100000:
        return {'x_hat': np.nan, 'f_hat': np.nan, 'L_k': (b - a) / (n_pts - 1), 'N_f': n_pts, 'reason': 'превышен лимит'}
    xs = np.linspace(a, b, n_pts)
    fs = [func(x) for x in xs]
    idx = np.argmin(fs)
    step = (b - a) / (n_pts - 1)
    return {'x_hat': xs[idx], 'f_hat': fs[idx], 'L_k': 2 * step, 'N_f': n_pts, 'reason': 'точность достигнута'}

def dichotomy_accuracy(func, a, b, eps_x, delta=1e-7):
    N_f = 0
    ak, bk = a, b
    while (bk - ak) > 2 * eps_x:
        xm = (ak + bk) / 2
        c_pt, d_pt = xm - delta, xm + delta
        fc, fd = func(c_pt), func(d_pt)
        N_f += 2
        if fc <= fd:
            bk = d_pt
        else:
            ak = c_pt
    x_hat = (ak + bk) / 2
    f_hat = func(x_hat)
    N_f += 1
    return {'x_hat': x_hat, 'f_hat': f_hat, 'L_k': bk - ak, 'N_f': N_f, 'reason': 'точность достигнута'}

def golden_accuracy(func, a, b, eps_x):
    phi = (3 - 5**0.5) / 2
    ak, bk = a, b
    c_pt = ak + (bk - ak) * phi
    d_pt = bk - (bk - ak) * phi
    fc, fd = func(c_pt), func(d_pt)
    N_f = 2
    while (bk - ak) > 2 * eps_x:
        if fc <= fd:
            bk = d_pt
            d_pt = c_pt
            fd = fc
            c_pt = ak + (bk - ak) * phi
            fc = func(c_pt)
        else:
            ak = c_pt
            c_pt = d_pt
            fc = fd
            d_pt = bk - (bk - ak) * phi
            fd = func(d_pt)
        N_f += 1
    x_hat = (ak + bk) / 2
    f_hat = func(x_hat)
    N_f += 1
    return {'x_hat': x_hat, 'f_hat': f_hat, 'L_k': bk - ak, 'N_f': N_f, 'reason': 'точность достигнута'}

def fibonacci_accuracy(func, a, b, eps_x):
    fib = [1, 1]
    while (b - a) / fib[-1] > eps_x:
        fib.append(fib[-1] + fib[-2])
    n = len(fib) - 1
    ak, bk = a, b
    k = 1
    c_pt = ak + (fib[n - k - 1] / fib[n - k + 1]) * (bk - ak)
    d_pt = ak + (fib[n - k] / fib[n - k + 1]) * (bk - ak)
    fc, fd = func(c_pt), func(d_pt)
    N_f = 2
    for k in range(1, n - 1):
        if fc <= fd:
            bk = d_pt
            d_pt = c_pt
            fd = fc
            c_pt = ak + (fib[n - k - 2] / fib[n - k]) * (bk - ak)
            fc = func(c_pt)
        else:
            ak = c_pt
            c_pt = d_pt
            fc = fd
            d_pt = ak + (fib[n - k - 1] / fib[n - k]) * (bk - ak)
            fd = func(d_pt)
        N_f += 1
    x_hat = (ak + bk) / 2
    f_hat = func(x_hat)
    N_f += 1
    return {'x_hat': x_hat, 'f_hat': f_hat, 'L_k': bk - ak, 'N_f': N_f, 'reason': 'точность достигнута'}

def grid_budget(func, a, b, N_budget):
    xs = np.linspace(a, b, N_budget)
    fs = [func(x) for x in xs]
    idx = np.argmin(fs)
    step = (b - a) / (N_budget - 1)
    return {'x_hat': xs[idx], 'f_hat': fs[idx], 'L_k': 2 * step, 'N_f': N_budget, 'reason': 'бюджет исчерпан'}

def dichotomy_budget(func, a, b, N_budget, delta=1e-7):
    fa, fb = func(a), func(b)
    N_f = 2
    max_iter = (N_budget - 3) // 2
    ak, bk = a, b
    for _ in range(max_iter):
        xm = (ak + bk) / 2
        c_pt, d_pt = xm - delta, xm + delta
        fc, fd = func(c_pt), func(d_pt)
        N_f += 2
        if fc <= fd:
            bk = d_pt
        else:
            ak = c_pt
    x_hat = (ak + bk) / 2
    f_hat = func(x_hat)
    N_f += 1
    return {'x_hat': x_hat, 'f_hat': f_hat, 'L_k': bk - ak, 'N_f': N_f, 'reason': 'бюджет исчерпан'}

def golden_budget(func, a, b, N_budget):
    fa, fb = func(a), func(b)
    N_f = 2
    max_iter = N_budget - 4
    phi = (3 - 5**0.5) / 2
    ak, bk = a, b
    c_pt = ak + (bk - ak) * phi
    d_pt = bk - (bk - ak) * phi
    fc, fd = func(c_pt), func(d_pt)
    N_f += 2
    for _ in range(max_iter - 1):
        if fc <= fd:
            bk = d_pt
            d_pt = c_pt
            fd = fc
            c_pt = ak + (bk - ak) * phi
            fc = func(c_pt)
        else:
            ak = c_pt
            c_pt = d_pt
            fc = fd
            d_pt = bk - (bk - ak) * phi
            fd = func(d_pt)
        N_f += 1
    x_hat = (ak + bk) / 2
    f_hat = func(x_hat)
    N_f += 1
    return {'x_hat': x_hat, 'f_hat': f_hat, 'L_k': bk - ak, 'N_f': N_f, 'reason': 'бюджет исчерпан'}

def fibonacci_budget(func, a, b, N_budget):
    fa, fb = func(a), func(b)
    N_f = 2
    n = N_budget - 3
    fib = [1, 1]
    for _ in range(n + 2):
        fib.append(fib[-1] + fib[-2])
    ak, bk = a, b
    c_pt = ak + (fib[n - 2] / fib[n]) * (bk - ak)
    d_pt = ak + (fib[n - 1] / fib[n]) * (bk - ak)
    fc, fd = func(c_pt), func(d_pt)
    N_f += 2
    for k in range(1, n - 1):
        if fc <= fd:
            bk = d_pt
            d_pt = c_pt
            fd = fc
            c_pt = ak + (fib[n - k - 2] / fib[n - k]) * (bk - ak)
            fc = func(c_pt)
        else:
            ak = c_pt
            c_pt = d_pt
            fc = fd
            d_pt = ak + (fib[n - k - 1] / fib[n - k]) * (bk - ak)
            fd = func(d_pt)
        N_f += 1
    x_hat = (ak + bk) / 2
    f_hat = func(x_hat)
    N_f += 1
    return {'x_hat': x_hat, 'f_hat': f_hat, 'L_k': bk - ak, 'N_f': N_f, 'reason': 'бюджет исчерпан'}

rows_acc = []
for fname, (f_func, x_star, f_star, dist_x) in functions.items():
    for eps in [1e-2, 1e-4, 1e-6]:
        for mname, mfunc in [('Сетка', grid_accuracy), ('Дихотомия', dichotomy_accuracy),
                             ('Золотое сечение', golden_accuracy), ('Фибоначчи', fibonacci_accuracy)]:
            res = mfunc(f_func, a, b, eps)
            if res['reason'] == 'превышен лимит':
                E_x, E_f = np.nan, np.nan
            else:
                E_x = dist_x(res['x_hat'])
                E_f = res['f_hat'] - f_star
            rows_acc.append({
                'Функция': fname, 'Метод': mname, 'eps_x': eps,
                'N_f': res['N_f'], 'L_k': res['L_k'], 'x_hat': res['x_hat'],
                'E_x': E_x, 'E_f': E_f, 'Причина': res['reason']
            })

df_acc = pd.DataFrame(rows_acc)

rows_bud = []
for fname in ['f3', 'f6']:
    f_func, x_star, f_star, dist_x = functions[fname]
    for N_bud in [10, 20, 40]:
        for mname, mfunc in [('Сетка', grid_budget), ('Дихотомия', dichotomy_budget),
                             ('Золотое сечение', golden_budget), ('Фибоначчи', fibonacci_budget)]:
            res = mfunc(f_func, a, b, N_bud)
            E_x = dist_x(res['x_hat'])
            E_f = res['f_hat'] - f_star
            rows_bud.append({
                'Функция': fname, 'Метод': mname, 'Бюджет N': N_bud,
                'N_f': res['N_f'], 'L_k': res['L_k'], 'x_hat': res['x_hat'],
                'E_x': E_x, 'E_f': E_f, 'Причина': res['reason']
            })

df_bud = pd.DataFrame(rows_bud)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("--- РЕЗУЛЬТАТЫ ДЛЯ ЗАДАННОЙ ТОЧНОСТИ ---")
print(df_acc.to_string(index=False))

print("\n--- РЕЗУЛЬТАТЫ ДЛЯ ФИКСИРОВАННОГО БЮДЖЕТА ---")
print(df_bud.to_string(index=False))

plt.figure(figsize=(10, 6))
df_f3 = df_acc[(df_acc['Функция'] == 'f3') & (df_acc['Метод'] != 'Сетка')]

for mname in df_f3['Метод'].unique():
    subset = df_f3[df_f3['Метод'] == mname].dropna(subset=['N_f'])
    plt.plot(subset['eps_x'], subset['N_f'], marker='o', label=mname)

plt.xscale('log')
plt.gca().invert_xaxis()
plt.xlabel('Точность eps_x')
plt.ylabel('Число вычислений N_f')
plt.title('Зависимость N_f от точности (без сеточного поиска)')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()
plt.show()