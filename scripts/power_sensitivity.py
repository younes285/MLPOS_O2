"""Separate reproducible entry point for 90%-power and baseline uncertainty scenarios."""
from power_analysis import calculate, write

if __name__ == '__main__':
    _, sensitivity = calculate()
    write('reports/phase6_power_sensitivity.json', sensitivity)
    print('Saved 90%-power and pilot-baseline sensitivity scenarios; no final experiment executed.')
