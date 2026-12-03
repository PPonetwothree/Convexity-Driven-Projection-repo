"""Compare regenerated CSV summaries without requiring identical float printing."""
import numpy as np
import pandas as pd


def compare_csv(expected, actual, atol=1e-13, rtol=1e-12):
    """Keep schema, order, labels, integer counts and missingness exact.

    Only floating columns permit the stated roundoff tolerance. Published
    LaTeX tables and macros are checked separately with byte equality.
    """
    a, b = pd.read_csv(expected), pd.read_csv(actual)
    result = {'passed': True, 'atol': atol, 'rtol': rtol, 'columns': {}}
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        result.update(passed=False, reason='Schema or row count differs')
        return result
    for name in a:
        x, y = a[name], b[name]
        exact = x.equals(y)
        floating = pd.api.types.is_float_dtype(x) and pd.api.types.is_float_dtype(y)
        if floating:
            same_missing = np.array_equal(x.isna(), y.isna())
            ok = same_missing and np.allclose(x, y, atol=atol, rtol=rtol, equal_nan=True)
            finite = np.isfinite(x) & np.isfinite(y)
            maximum = float(np.max(np.abs(x[finite] - y[finite]))) if finite.any() else 0.0
            result['columns'][name] = {'passed': bool(ok), 'exact': exact,
                                       'maximum_absolute_difference': maximum}
        else:
            ok = exact
            result['columns'][name] = {'passed': bool(ok), 'exact': exact}
        result['passed'] &= bool(ok)
    return result
