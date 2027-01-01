"""Run in.si for growing cells until one fails. Writes results.csv."""
import csv
import re
import subprocess

# Replace with your LAMMPS command
LAMMPS = 'lmp -k on g 1 -sf kk -pk kokkos newton on neigh half'.split()
WARMUP, MAX_STEPS, MIN_STEPS = 100, 1000, 200
TARGET = 240  # seconds. Large cells use fewer timed steps, down to MIN_STEPS.
SIZES = [*range(2, 17, 2), *range(18, 39, 4), *range(46, 200, 8)]  # 8 * size^3 atoms

rows = {}


def run(size):
    """Time one cell. Return False if LAMMPS fails, for example out of memory."""
    atoms, steps = 8 * size**3, MAX_STEPS
    if rows:
        last = rows[max(rows)]
        estimate = last['seconds'] / last['steps'] * atoms / last['atoms']
        steps = min(MAX_STEPS, max(MIN_STEPS, int(TARGET / estimate) // 100 * 100))
    log = f'log.{size}'
    command = [*LAMMPS, '-in', 'in.si', '-log', log, '-screen', 'none']
    for name, value in (('size', size), ('warmup', WARMUP), ('steps', steps)):
        command += ['-var', name, str(value)]
    if subprocess.run(command).returncode:
        print(f'{atoms:>10,} atoms  failed, see {log}', flush=True)
        return False
    times = re.findall(r'^Loop time of (\S+)', open(log).read(), re.M)
    seconds = float(times[-1])  # the timed run
    speed = steps * 1e-6 / seconds * 86400  # 1 step = 1e-6 ns
    rows[size] = dict(atoms=atoms, steps=steps, seconds=seconds, ns_per_day=speed)
    print(f'{atoms:>10,} atoms  {speed:.4g} ns/day', flush=True)
    return True


failed = next((size for size in SIZES if not run(size)), None)
# narrow down the largest cell that fits
while failed and rows and failed - max(rows) > 2:
    size = max(rows) + max(2, (failed - max(rows)) // 4 * 2)
    if not run(size):
        failed = size

with open('results.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, ['atoms', 'steps', 'seconds', 'ns_per_day'])
    writer.writeheader()
    writer.writerows(rows[size] for size in sorted(rows))
