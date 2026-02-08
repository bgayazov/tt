import numpy as np


def u_func(x):
    return 0.5 * x * (x - 1.0)

def tt_svd_from_full(full, eps=0.0, order="C"):
    shape = list(full.shape)
    d = len(shape)
    r_prev = 1
    cores = []

    norm_full = np.linalg.norm(full.ravel())
    delta = (eps * norm_full / np.sqrt(max(d - 1, 1))) if eps > 0 else 0.0

    C = full.reshape(shape, order=order)

    for k in range(d - 1):
        n_k = shape[k]
        right = int(np.prod(shape[k + 1:], dtype=int))
        C = C.reshape((r_prev * n_k, right), order=order)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)

        if delta > 0:
            s2 = s**2
            total = float(s2.sum())
            prefix = np.cumsum(s2)
            thr = delta**2

            keep = len(s)
            for kk in range(1, len(s) + 1):
                discarded = total - prefix[kk - 1]
                if discarded <= thr:
                    keep = kk
                    break
            keep = max(keep, 1)
        else:
            keep = len(s)

        U, s, Vt = U[:, :keep], s[:keep], Vt[:keep, :]
        r_k = keep

        Gk = U.reshape((r_prev, n_k, r_k), order=order)
        cores.append(Gk)

        C = (s[:, None] * Vt)
        r_prev = r_k

    n_d = shape[-1]
    Gd = C.reshape((r_prev, n_d, 1), order=order)
    cores.append(Gd)

    return cores

def tt_to_vector(cores, order="C"):
    X = cores[0][0, :, :]
    for G in cores[1:]:
        X = np.tensordot(X, G, axes=([-1], [0]))
    X = np.squeeze(X, axis=-1)

    shape = [G.shape[1] for G in cores]
    full = X.reshape(shape, order=order)
    return full.reshape(-1, order=order)

def errors_two(u_true, u_approx):
    diff = u_approx - u_true
    err_max = np.max(np.abs(diff))  # 1) максимум
    err_E = np.linalg.norm(diff) / (np.linalg.norm(u_true) + 1e-300)
    return err_max, err_E


L = 10
n = 2**L
shape = [2] * L
eps = 1e-8
order = "C"

x = np.linspace(0.0, 1000.0, n)
u = u_func(x)
U_full = u.reshape(shape, order=order)

cores = tt_svd_from_full(U_full, eps=eps, order=order)
u_rec = tt_to_vector(cores, order=order)

err_max, err_E = errors_two(u, u_rec)

print("n =", n, "\nshape =", shape, "eps =", eps)
print("TT-ranks:", [1] + [G.shape[2] for G in cores])
print("err_max    =", err_max)
print("err_E =", err_E)

