import numpy as np
from numpy.linalg import LinAlgError
import scipy
from time import perf_counter
import warnings
import scipy.linalg
import scipy.optimize
import scipy.sparse
from collections import defaultdict


class LineSearchTool(object):
    """
    Line search tool for adaptively tuning the step size of the algorithm.

    method : String containing 'Wolfe', 'Armijo' or 'Constant'
        Method of tuning step-size.
        Must be be one of the following strings:
            - 'Wolfe' -- enforce strong Wolfe conditions;
            - 'Armijo" -- adaptive Armijo rule;
            - 'Constant' -- constant step size.
    kwargs :
        Additional parameters of line_search method:

        If method == 'Wolfe':
            c1, c2 : Constants for strong Wolfe conditions
            alpha_0 : Starting point for the backtracking procedure
                to be used in Armijo method in case of failure of Wolfe method.
        If method == 'Armijo':
            c1 : Constant for Armijo rule
            alpha_0 : Starting point for the backtracking procedure.
        If method == 'Constant':
            c : The step size which is returned on every step.
    """
    def __init__(self, method='Wolfe', **kwargs):
        self._method = method
        if self._method == 'Wolfe':
            self.c1 = kwargs.get('c1', 1e-4)
            self.c2 = kwargs.get('c2', 0.9)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Armijo':
            self.c1 = kwargs.get('c1', 1e-4)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Constant':
            self.c = kwargs.get('c', 1.0)
        else:
            raise ValueError('Unknown method {}'.format(method))

    def line_search(self, oracle, x_k, d_k, previous_alpha=None):
        """
        Finds the step size alpha for a given starting point x_k
        and for a given search direction d_k that satisfies necessary
        conditions for phi(alpha) = oracle.func(x_k + alpha * d_k).

        Parameters
        ----------
        oracle : BaseSmoothOracle-descendant object
            Oracle with .func_directional() and .grad_directional() methods implemented for computing
            function values and its directional derivatives.
        x_k : np.array
            Starting point
        d_k : np.array
            Search direction
        previous_alpha : float or None
            Starting point to use instead of self.alpha_0 to keep the progress from
             previous steps. If None, self.alpha_0, is used as a starting point.

        Returns
        -------
        alpha : float or None if failure
            Chosen step size
        """
        # У постоянного шага длина уже задана
        if self._method == 'Constant':
            return self.c

        if self._method == 'Wolfe':
            # SciPy одновременно проверяет достаточное убывание и кривизну
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='The line search algorithm did not converge.*')
                result = scipy.optimize.line_search(
                    oracle.func, oracle.grad, x_k, d_k,
                    c1=self.c1, c2=self.c2
                )

            alpha = result.alpha if hasattr(result, 'alpha') else result[0]
            if alpha is not None and np.isfinite(alpha) and alpha > 0:
                return float(alpha)

        # Армихо применяю и в случае, если Вульф не нашёл шаг
        alpha = self.alpha_0 if previous_alpha is None else previous_alpha
        value = oracle.func_directional(x_k, d_k, 0)
        slope = oracle.grad_directional(x_k, d_k, 0)

        if not (_finite(value) and _finite(slope) and _finite(alpha)):
            return None

        # Сравниваю уменьшение функции с требуемым по условию Армихо
        while alpha > 0:
            trial = oracle.func_directional(x_k, d_k, alpha)

            if not _finite(trial):
                return None

            if trial <= value + self.c1 * alpha * slope:
                return float(alpha)

            alpha = alpha / 2

        return None


def _finite(value):
    """Проверка на пропущенные значения и переполнение."""
    if value is None:
        return False
    try:
        return bool(np.all(np.isfinite(value)))
    except TypeError:
        # np.squeeze(None) даёт массив с типом object
        return False


def _newton_direction(oracle, x, grad):
    # Решаем H d = -g через разложение Холецкого
    H = oracle.hess(x)
    if H is None:
        return None
    if scipy.sparse.issparse(H):
        H = H.toarray(order='F')
    if not _finite(H):
        return None

    # Оракул регрессии создаёт новый H на каждом шаге.
    # Можно хранить разложение в той же памяти, что и эту большую матрицу.
    temporary = getattr(oracle, 'hess_is_temporary', False)
    factor = scipy.linalg.cho_factor(
        H, lower=True, overwrite_a=temporary, check_finite=False
    )
    return scipy.linalg.cho_solve(factor, -grad, check_finite=False)


def _descent(oracle, x_0, tolerance, max_iter, line_search_options,
             trace, display, use_newton):
    """Общие действия для двух методов, включая проверку последней точки."""
    start = perf_counter()
    history = defaultdict(list) if trace else None
    step_tool = LineSearchTool(**(line_search_options or {}))
    x = np.array(x_0, dtype=float, copy=True)
    previous_alpha = None

    try:
        # После max_iter переходов есть ещё последняя точка для проверки
        for k in range(max_iter + 1):
            if not _finite(x):
                return x, 'computational_error', history

            value = oracle.func(x)
            grad = oracle.grad(x)
            if not (_finite(value) and _finite(grad)):
                return x, 'computational_error', history

            grad_sq = np.dot(grad, grad)
            if not np.isfinite(grad_sq):
                return x, 'computational_error', history

            if k == 0:
                initial_sq = grad_sq

            if trace:
                history['time'].append(perf_counter() - start)
                history['func'].append(value)
                history['grad_norm'].append(np.sqrt(grad_sq))
                if x.size <= 2:
                    history['x'].append(x.copy())

            if display:
                print(k, 'f =', value, '||grad|| =', np.sqrt(grad_sq))

            # И в начальной, и в текущей точке сравниваю КВАДРАТЫ норм
            if grad_sq <= tolerance * initial_sq:
                return x, 'success', history
            if k == max_iter:
                return x, 'iterations_exceeded', history

            if use_newton:
                try:
                    direction = _newton_direction(oracle, x, grad)
                except LinAlgError:
                    return x, 'newton_direction_error', history
                # В методе Ньютона подбор всегда начинаю с единицы
                previous_alpha = 1.0
            else:
                direction = -grad

            if not _finite(direction):
                return x, 'computational_error', history

            alpha = step_tool.line_search(
                oracle, x, direction, previous_alpha=previous_alpha
            )
            if not _finite(alpha) or alpha <= 0:
                return x, 'computational_error', history

            x = x + alpha * direction
            if not use_newton:
                # На следующей итерации пробую удвоенный предыдущий шаг
                previous_alpha = 2 * alpha

    except (FloatingPointError, OverflowError):
        return x, 'computational_error', history


def gradient_descent(oracle, x_0, tolerance=1e-5, max_iter=10000,
                     line_search_options=None, trace=False, display=False):
    """
    Gradient descent optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively.
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.
        Printing format and is up to a student and is not checked in any way.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        "success" or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time in seconds passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = gradient_descent(oracle, np.zeros(5), line_search_options={'method': 'Armijo', 'c1': 1e-4})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    return _descent(oracle, x_0, tolerance, max_iter, line_search_options,
                    trace, display, use_newton=False)


def newton(oracle, x_0, tolerance=1e-5, max_iter=100,
           line_search_options=None, trace=False, display=False):
    """
    Newton's optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively. If the Hessian
        returned by the oracle is not positive-definite method stops with message="newton_direction_error"
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'newton_direction_error': in case of failure of solving linear system with Hessian matrix (e.g. non-invertible matrix).
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = newton(oracle, np.zeros(5), line_search_options={'method': 'Constant', 'c': 1.0})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    return _descent(oracle, x_0, tolerance, max_iter, line_search_options,
                    trace, display, use_newton=True)
