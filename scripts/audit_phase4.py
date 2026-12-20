"""Compatibility entry point and strict comparison helper for Phase 4 verification.

The pre-correction audit script is preserved in the DVC history archive.
"""
import math


def same(actual, expected, path='root'):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            same(actual[key], expected[key], path + '.' + str(key))
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, path + '.' + str(i))
    elif type(expected) is float:
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


if __name__ == '__main__':
    from verify_phase4 import main
    main()
