import numpy as np
import scipy.sparse
from scipy.special import expit


class BaseSmoothOracle(object):
    """
    Base class for implementation of oracles.
    """
    def func(self, x):
        """
        Computes the value of function at point x.
        """
        raise NotImplementedError('Func oracle is not implemented.')

    def grad(self, x):
        """
        Computes the gradient at point x.
        """
        raise NotImplementedError('Grad oracle is not implemented.')

    def hess(self, x):
        """
        Computes the Hessian matrix at point x.
        """
        raise NotImplementedError('Hessian oracle is not implemented.')

    def func_directional(self, x, d, alpha):
        """
        Computes phi(alpha) = f(x + alpha*d).
        """
        return np.squeeze(self.func(x + alpha * d))

    def grad_directional(self, x, d, alpha):
        """
        Computes phi'(alpha) = (f(x + alpha*d))'_{alpha}
        """
        return np.squeeze(self.grad(x + alpha * d).dot(d))


class QuadraticOracle(BaseSmoothOracle):
    """
    Oracle for quadratic function:
       func(x) = 1/2 x^TAx - b^Tx.
    """

    def __init__(self, A, b):
        if not scipy.sparse.isspmatrix_dia(A) and not np.allclose(A, A.T):
            raise ValueError('A should be a symmetric matrix.')
        self.A = A
        self.b = b

    def func(self, x):
        return 0.5 * np.dot(self.A.dot(x), x) - self.b.dot(x)

    def grad(self, x):
        return self.A.dot(x) - self.b

    def hess(self, x):
        return self.A 


class LogRegL2Oracle(BaseSmoothOracle):
    """
    Oracle for logistic regression with l2 regularization:
         func(x) = 1/m sum_i log(1 + exp(-b_i * a_i^T x)) + regcoef / 2 ||x||_2^2.

    Parameters
    ----------
        A : np.array or scipy.sparse.csr_matrix of shape (m, n)
            Feature matrix (training sample).
        b : np.array of shape (m,)
            Labels vector with values in {-1, 1}.
        regcoef : float
            Regularization coefficient.
    """
    # Каждый вызов hess возвращает отдельную матрицу, её можно перезаписать
    hess_is_temporary = True

    def __init__(self, A, b, regcoef):
        self.A = A
        self.b = np.asarray(b, dtype=float).reshape(-1)
        self.regcoef = regcoef
        self._m = A.shape[0]

    def func(self, x):
        # Одна строка A — один объект, z содержит значения для всей выборки
        z = self.b * self.A.dot(x)
        loss = np.logaddexp(0, -z).mean()
        penalty = self.regcoef * np.dot(x, x) / 2
        return loss + penalty

    def grad(self, x):
        z = self.b * self.A.dot(x)
        p = expit(-z)
        grad_loss = -self.A.T.dot(self.b * p) / self._m
        return grad_loss + self.regcoef * x

    def hess(self, x):
        z = self.b * self.A.dot(x)
        # expit(z) = 1 - expit(-z), в таком виде устойчивее на больших z
        s = expit(-z) * expit(z)

        # Умножаем каждую строку на своё число вместо создания матрицы m на m
        if scipy.sparse.issparse(self.A):
            weighted = self.A.multiply(s[:, None]).tocsr()
            H = self.A.T.dot(weighted).toarray(order='F')
        else:
            weighted = self.A * s[:, None]
            H = self.A.T.dot(weighted)

        H /= self._m

        # Добавляем lambda только на диагональ, не занимаем память под ещё одну матрицу
        diag = np.diag_indices_from(H)
        H[diag] += self.regcoef
        return H


def grad_finite_diff(func, x, eps=1e-8):
    """
    Returns approximation of the gradient using finite differences:
        result_i := (f(x + eps * e_i) - f(x)) / eps,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    # По очереди меняю на eps только одну координату
    x = np.asarray(x, dtype=float)
    value = func(x)
    grad = np.zeros_like(x)

    for i in range(len(x)):
        point = x.copy()
        point[i] += eps
        grad[i] = (func(point) - value) / eps

    return grad


def hess_finite_diff(func, x, eps=1e-5):
    """
    Returns approximation of the Hessian using finite differences:
        result_{ij} := (f(x + eps * e_i + eps * e_j)
                               - f(x + eps * e_i) 
                               - f(x + eps * e_j)
                               + f(x)) / eps^2,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    H = np.zeros((n, n))
    value = func(x)

    # Сначала сохраняю значения при сдвиге по одной координате
    shifts = eps * np.eye(n)
    shifted = [func(x + step) for step in shifts]

    # Если i и j совпадают, получаю сдвиг на 2 * eps
    for i in range(n):
        for j in range(i, n):
            both = func(x + shifts[i] + shifts[j])
            H[i, j] = (both - shifted[i] - shifted[j] + value) / eps**2
            H[j, i] = H[i, j]

    return H
