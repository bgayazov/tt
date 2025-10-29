import numpy as np

def u_func(x):
    return 0.5 * x * (x - 1.0)

def tt_svd_from_full(full, eps=0.0):

    shape = list(full.shape)
    d = len(shape)
    r_prev = 1
    cores = []

    norm_full = np.linalg.norm(full.ravel())
    delta = (eps * norm_full / np.sqrt(max(d - 1, 1))) if eps > 0 else 0.0

    C = full.reshape(shape, order="C")
    for k in range(d - 1):
        n_k = shape[k]
        right = int(np.prod(shape[k+1:], dtype=int))
        C = C.reshape((r_prev * n_k, right), order="C")


        U, s, Vt = np.linalg.svd(C, full_matrices=False)


        if delta > 0:
            keep = np.sum(s >= delta)
            if keep == 0:
                keep = 1
        else:
            keep = len(s)

        U = U[:, :keep]
        s = s[:keep]
        Vt = Vt[:keep, :]
        r_k = keep


        Gk = U.reshape((r_prev, n_k, r_k), order="C")
        cores.append(Gk)


        C = (s[:, None] * Vt)
        r_prev = r_k


    n_d = shape[-1]
    Gd = C.reshape((r_prev, n_d, 1), order="C")
    cores.append(Gd)
    return cores


L = 10
n = 2**L
shape = [2]*L
eps = 1e-8

x = np.linspace(0.0, 1.0, n)
u = u_func(x)
U_full = u.reshape(shape, order="C")

cores = tt_svd_from_full(U_full, eps=eps)
ranks = [cores[0].shape[0]] + [G.shape[2] for G in cores]
print("modes:", shape)
print("TT-ranks:", ranks)

# проверка на несколько случайных точек:
rng = np.random.default_rng(0)
for _ in range(3):
    bits = rng.integers(0, 2, size=L)  # точка на {0,1}^L
    # TT-оценка
    cur = np.array([[1.0]])
    for k in range(L):
        cur = cur @ cores[k][:, bits[k], :]
    val_tt = float(cur.squeeze())
    val_ref = U_full[tuple(bits)]
    print("err =", abs(val_tt - val_ref))



for k, G in enumerate(cores, 1):
    print(f"G_{k}.shape = {G.shape}")



for j, G in enumerate(cores, 1):
    print(f"G{j}.shape = {G.shape}")


k = 2
Gk = cores[k]
for ik in range(Gk.shape[1]):
    M = Gk[:, ik, :]
    print(f"G{k+1}({ik}).shape =", M.shape)


a, b = 0, 0
fiber_phys = Gk[a, :, b]
print("fiber over physical mode:", fiber_phys)


ik = 0
M = Gk[:, ik, :]
print(M)


