"""Shared pytest configuration: explicit markers for tests that need local DVC-restored data."""


def pytest_configure(config):
    config.addinivalue_line(
        'markers',
        'requires_data: needs DVC-restored data or artifacts (data/processed, artifacts/); '
        'deselected in CI with -m "not requires_data", always run locally')
