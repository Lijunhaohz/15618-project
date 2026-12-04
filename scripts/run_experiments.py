#!/usr/bin/env python3
"""Reproducible CPU/CUDA sweeps and optional Nsight collection (standard library only)."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import statistics
from tempfile import TemporaryDirectory
from profiling import collect
from cuda_environment import configure_cuda_environment
from compact_results import compact_results

ROOT = Path(__file__).resolve().parents[1]
TIMING = re.compile(r'^(.*?)\s+median=\s*([\d.eE+-]+) ms\s+min=\s*([\d.eE+-]+) ms\s+max=\s*([\d.eE+-]+) ms$')
ERROR = re.compile(r'^(.*?): max_abs=([\d.eE+-]+) rmse=([\d.eE+-]+)')
DEVICE_MEMORY = re.compile(r'^Device memory: trial=(\d+) peak_bytes=(\d+) allocated_bytes=(\d+) allocations=(\d+) live_bytes=(\d+)$')
CUDA_WALL = 'Fuse incl. transfers (wall)'
GAUSSIAN = 'Gaussian pyramids (events)'
LAPLACIAN = 'Laplacian pyramids (events)'
NEIGHBORHOOD_ENV = 'FUSION_CUDA_NEIGHBORHOOD'
EXECUTION_ENV = 'FUSION_CUDA_EXECUTION'
MEMORY_BUDGET_ENV = 'FUSION_CUDA_MEMORY_BUDGET_MIB'
BATCH_SIZE_ENV = 'FUSION_CUDA_BATCH_SIZE'
EXECUTION_PLAN = re.compile(r'^CUDA execution: trial=\d+ mode=(\w+) batch_size=(\d+) estimated_peak_bytes=(\d+)$')
NEIGHBORHOOD_VARIANTS = ('baseline', 'tiled', 'fused', 'tiled-fused')
CUDA_ERROR = 'Uninstrumented CUDA vs CPU'


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return result


def run(command, log, required=True):
    print(shlex.join(map(str, command)), flush=True)
    with log.open('w') as stream:
        stream.write('$ ' + shlex.join(map(str, command)) + '\n')
        stream.flush()
        result = subprocess.run(list(map(str, command)), cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT)
    if required and result.returncode:
        print(log.read_text()[-12000:], file=sys.stderr)
        raise RuntimeError(f'Command failed ({result.returncode}); see {log}')
    return result.returncode


def build_commands(build, enable_cuda):
    return [
        ['cmake', '-S', ROOT, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
         '-DFUSION_ENABLE_CUDA=' + ('ON' if enable_cuda else 'OFF')],
        ['cmake', '--build', build, '--parallel'],
        ['ctest', '--test-dir', build, '--output-on-failure'],
    ]


def select_exposures(files, count):
    # Spread selections over the whole bracket.
    return [files[len(files) // 2]] if count == 1 else [
        files[round(i * (len(files) - 1) / (count - 1))] for i in range(count)]


def dataset_files(directory):
    return sorted(p for p in directory.iterdir()
                  if p.suffix.lower() in ('.png', '.ppm', '.jpg', '.jpeg'))


def capture(command, env=None):
    result = subprocess.run(list(map(str, command)), cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}): {shlex.join(map(str, command))}'
                           f'\n{result.stdout[-12000:]}')
    return result.stdout


def benchmark_metrics(text, trials, required_timings, case):
    timings = {}
    memory = []
    error = None
    for line in text.splitlines():
        if match := TIMING.match(line):
            timings[match[1]] = match[2]
        if match := DEVICE_MEMORY.match(line):
            memory.append((int(match[2]), int(match[4])))
        if (match := ERROR.match(line)) and match[1] == CUDA_ERROR:
            error = (match[2], match[3])
    if any(metric not in timings for metric in required_timings) or len(memory) != trials or error is None:
        raise RuntimeError(f'Missing CUDA benchmark metrics for {case}')
    return timings, memory, error


def summarize_memory(samples):
    return (statistics.median(allocations for _, allocations in samples),
            f'{max(peak for peak, _ in samples) / 2**20:.3f}')


def compare_execution(args, scenes, build, output):
    for directory, files in scenes:
        if max(args.counts) > len(files):
            raise RuntimeError(f'{directory} has {len(files)} exposures. Check --counts.')

    if not args.skip_build:
        configure_cuda_environment()
        for command in build_commands(build, True):
            capture(command)

    rows = []
    variant = os.environ.get(NEIGHBORHOOD_ENV) or 'baseline'
    env = {**os.environ, NEIGHBORHOOD_ENV: variant}
    env.pop(MEMORY_BUDGET_ENV, None)
    env.pop(BATCH_SIZE_ENV, None)
    modes = ('resident', 'incremental', 'auto') if args.memory_budget_mib else ('resident', 'incremental')
    for index, (directory, files) in enumerate(scenes):
        for count in sorted(set(args.counts)):
            selected = select_exposures(files, count)
            for levels in sorted(set(args.levels)):
                case = f's{index}-{directory.name}-n{count}-l{levels}'
                command = [build / 'cuda_benchmark', '--levels', levels,
                           '--warmups', args.warmups, '--trials', args.trials, '--', *selected]
                measurements = []
                for mode in modes:
                    trial_env = {**env, EXECUTION_ENV: mode}
                    if mode == 'auto':
                        trial_env[MEMORY_BUDGET_ENV] = str(args.memory_budget_mib)
                    text = capture(command, env=trial_env)
                    timings, memory, error = benchmark_metrics(text, args.trials, (CUDA_WALL,),
                                                               f'{case} ({mode})')
                    allocations, peak = summarize_memory(memory)
                    measurements.extend([timings[CUDA_WALL], peak, allocations, *error])
                    if mode == 'auto':
                        plans = [match.groups() for line in text.splitlines()
                                 if (match := EXECUTION_PLAN.match(line))]
                        if len(plans) != args.trials or len(set(plans)) != 1:
                            raise RuntimeError(f'Missing or inconsistent automatic CUDA plan for {case}')
                        selected_mode, batch, estimate = plans[0]
                        measurements.extend([args.memory_budget_mib, selected_mode, batch,
                                             f'{int(estimate) / 2**20:.3f}'])
                rows.append([case, variant, *measurements])

    with output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        fields = ('cuda_wall_ms', 'peak_mib', 'allocations', 'max_abs', 'rmse')
        header = ['case', 'neighborhood', *(f'{mode}_{field}' for mode in modes for field in fields)]
        if args.memory_budget_mib:
            header.extend(['budget_mib', 'auto_selected_mode', 'auto_batch_size', 'auto_estimated_peak_mib'])
        writer.writerow(header)
        writer.writerows(rows)
    print(f'Saved {output}')
    return 0


def compare_baseline(args, scenes, build, output):
    manifest = json.loads((args.baseline / 'manifest.json').read_text())
    for field in ('warmups', 'trials'):
        if manifest['arguments'][field] != getattr(args, field):
            raise RuntimeError(f'Use --{field} {manifest["arguments"][field]} to match the baseline')

    def baseline_rows(name):
        with (args.baseline / name).open(newline='') as stream:
            return list(csv.DictReader(stream))

    timings = {(row['case'], row['metric']): row['median_ms']
               for row in baseline_rows('timings.csv') if row['backend'] == 'cuda'}
    memory = {}
    for row in baseline_rows('device-memory.csv'):
        memory.setdefault(row['case'], []).append((int(row['peak_bytes']), int(row['allocations'])))
    errors = {row['case']: (row['max_abs'], row['rmse']) for row in baseline_rows('errors.csv')
              if row['comparison'] == CUDA_ERROR}

    required_timings = (CUDA_WALL, GAUSSIAN, LAPLACIAN)
    cases = []
    for index, (directory, files) in enumerate(scenes):
        if index >= len(manifest['datasets']):
            raise RuntimeError(f'No baseline dataset at index {index}: {directory}')
        baseline_files = manifest['datasets'][index]['files']
        if [row['sha256'] for row in baseline_files] != [
                hashlib.sha256(path.read_bytes()).hexdigest() for path in files]:
            raise RuntimeError(f'Dataset files or ordering differ from baseline: {directory}')
        baseline_scene = Path(manifest['datasets'][index]['directory']).name
        for count in sorted(set(args.counts)):
            for levels in sorted(set(args.levels)):
                case = f's{index}-{baseline_scene}-n{count}-l{levels}'
                if (count > len(files) or any((case, metric) not in timings for metric in required_timings)
                        or case not in memory or case not in errors):
                    raise RuntimeError(f'Missing baseline metrics for {case}. Check --counts and --levels.')
                cases.append((case, levels, select_exposures(files, count)))

    if not args.skip_build:
        configure_cuda_environment()
        for command in build_commands(build, True):
            capture(command)

    variants = (NEIGHBORHOOD_VARIANTS if args.compare_neighborhood else
                (os.environ.get(NEIGHBORHOOD_ENV) or 'baseline',))
    rows = []
    for case, levels, selected in cases:
        reference_wall = None
        for variant in variants:
            command = [build / 'cuda_benchmark', '--levels', levels,
                       '--warmups', args.warmups, '--trials', args.trials, '--', *selected]
            text = capture(command, env={**os.environ, NEIGHBORHOOD_ENV: variant})
            current_times, current_memory, current_error = benchmark_metrics(
                text, args.trials, required_timings, f'{case} ({variant})')
            old_wall = timings[case, CUDA_WALL]
            new_wall = current_times[CUDA_WALL]
            if args.compare_neighborhood and variant == 'baseline':
                reference_wall = float(new_wall)
            session_speedup = '' if reference_wall is None else f'{reference_wall / float(new_wall):.4f}'
            rows.append([case, variant, old_wall, new_wall,
                         f'{float(old_wall) / float(new_wall):.4f}', session_speedup,
                         timings[case, GAUSSIAN], current_times[GAUSSIAN],
                         timings[case, LAPLACIAN], current_times[LAPLACIAN],
                         *summarize_memory(memory[case]), *summarize_memory(current_memory),
                         *errors[case], *current_error])

    with output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'variant', 'baseline_cuda_wall_ms', 'current_cuda_wall_ms',
                         'wall_speedup', 'same_session_wall_speedup',
                         'baseline_gaussian_ms', 'current_gaussian_ms',
                         'baseline_laplacian_ms', 'current_laplacian_ms',
                         'baseline_allocations', 'baseline_peak_mib', 'current_allocations',
                         'current_peak_mib', 'baseline_max_abs', 'baseline_rmse',
                         'current_max_abs', 'current_rmse'])
        writer.writerows(rows)
    print(f'Saved {output}')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', action='append', type=Path,
                        help='repeat for each scene directory; default: data/memorial')
    parser.add_argument('--counts', nargs='+', type=positive)
    parser.add_argument('--levels', nargs='+', type=positive, default=[1, 2, 3, 4, 5])
    parser.add_argument('--backend', choices=['cpu', 'cuda', 'both'], default='both')
    parser.add_argument('--build-dir', type=Path, help='build directory (comparison defaults to a temporary build)')
    parser.add_argument('--output', type=Path, help='new results directory, or new CSV in a comparison mode')
    parser.add_argument('--baseline', type=Path, help='compare against a saved experiment directory and write only a CSV')
    parser.add_argument('--compare-neighborhood', action='store_true',
                        help='run baseline, tiled, fused, and tiled-fused in one session (requires --baseline)')
    parser.add_argument('--compare-execution', action='store_true',
                        help='compare resident and incremental CUDA in one session and write only a CSV')
    parser.add_argument('--memory-budget-mib', type=positive,
                        help='also benchmark automatic CUDA selection at this budget with --compare-execution')
    parser.add_argument('--trials', type=positive, default=10)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--skip-build', action='store_true', help='use an existing compatible Release build')
    parser.add_argument('--profile', choices=['none', 'nsys', 'ncu', 'both', 'perf', 'all'], default='all')
    parser.add_argument('--profile-count', nargs='+', type=positive, default=[3, 15])
    parser.add_argument('--profile-levels', nargs='+', type=positive, default=[1, 5])
    parser.add_argument('--ncu-launch-count', type=int, default=0, help='0 profiles every kernel launch')
    parser.add_argument('--ncu-set', choices=['basic', 'full'], default='full')
    parser.add_argument('--profile-scope', choices=['representative', 'all'], default='representative',
                        help='deep profiling for selected counts/depths per scene, or every case')
    parser.add_argument('--perf-repeats', type=positive, default=3)
    parser.add_argument('--perf-trials', type=positive, default=10)
    parser.add_argument('--perf-record', action='store_true', help='optional CPU call-stack sampling; disabled by default')
    parser.add_argument('--keep-raw', action='store_true', help='retain intermediate logs/debug artifacts')
    parser.add_argument('--save-images', action='store_true', help='save a fused PNG per case/backend')
    args = parser.parse_args()
    if args.counts is None:
        args.counts = [1, 3, 5, 9] if args.compare_execution else [1, 3, 5, 9, 15]
    if args.memory_budget_mib and not args.compare_execution:
        parser.error('--memory-budget-mib requires --compare-execution')
    if args.compare_execution and (args.baseline or args.compare_neighborhood):
        parser.error('--compare-execution runs its own resident reference')
    if args.compare_neighborhood and not args.baseline:
        parser.error('--compare-neighborhood requires --baseline')
    if args.warmups < 0:
        parser.error('--warmups must be nonnegative')
    if any(level > 5 for level in args.levels + args.profile_levels):
        parser.error('this project supports at most five pyramid levels')
    if args.ncu_launch_count < 0:
        parser.error('--ncu-launch-count must be nonnegative')
    if args.backend == 'cpu' and args.profile in ('nsys', 'ncu', 'both'):
        parser.error('GPU profiling requires --backend cuda or both')
    datasets = args.dataset or [ROOT / 'data/memorial']
    scenes = []
    for directory in datasets:
        directory = directory.resolve()
        if not directory.is_dir():
            parser.error(f'not a directory: {directory}')
        files = dataset_files(directory)
        if not files:
            parser.error(f'no PNG/PPM/JPEG images: {directory}')
        scenes.append((directory, files))
    if args.baseline or args.compare_execution:
        if args.backend == 'cpu' or args.save_images or args.keep_raw:
            parser.error('comparison modes require CUDA and are incompatible with --save-images and --keep-raw')
        if args.skip_build and args.build_dir is None:
            parser.error('comparison with --skip-build requires --build-dir')
        if args.output is None:
            parser.error('comparison requires --output pointing to a new CSV file')
        output = args.output.resolve()
        if output.exists() or not output.parent.is_dir():
            parser.error('--output must be a new file in an existing directory')
        with TemporaryDirectory(prefix='fusion-compare-') as temporary:
            build = args.build_dir.resolve() if args.build_dir else Path(temporary) / 'build'
            compare = compare_execution if args.compare_execution else compare_baseline
            return compare(args, scenes, build, output)
    if args.backend != 'cpu' and not args.skip_build:
        configure_cuda_environment()
    profiling = args.profile != 'none'
    out = (args.output or ROOT / 'output' / ('experiments-' + datetime.now().strftime('%Y%m%d-%H%M%S'))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    build = (args.build_dir or ROOT / 'build/experiments').resolve()
    backends = ['cpu', 'cuda'] if args.backend == 'both' else [args.backend]
    metadata = {'utc': datetime.now(timezone.utc).isoformat(), 'platform': platform.platform(),
                'arguments': vars(args).copy(),
                'compiler_environment': {key: os.environ.get(key) for key in
                                         ('CUDACXX', 'CUDAHOSTCXX', 'CC', 'CXX')}, 'datasets': [], 'profile_status': [], 'cases': {}}
    for directory, files in scenes:
        metadata['datasets'].append({'directory': str(directory), 'files': [
            {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]})
    (out / 'manifest.json').write_text(json.dumps(metadata, indent=2, default=str))
    for name, command in [('git-revision', ['git', 'rev-parse', 'HEAD']),
                          ('git-status', ['git', 'status', '--short']),
                          ('git-diff', ['git', 'diff']),
                          ('cpu-info', ['lscpu']), ('gpu-info', ['nvidia-smi', '-q']),
                          ('cuda-version', ['nvcc', '--version']),
                          ('perf-version', ['perf', '--version']),
                          ('nsys-version', ['nsys', '--version']), ('ncu-version', ['ncu', '--version'])]:
        if shutil.which(command[0]):
            run(command, out / (name + '.txt'), required=False)
    if not args.skip_build:
        for command, log in zip(build_commands(build, 'cuda' in backends),
                                ('configure.log', 'build.log', 'tests.log')):
            run(command, out / log)
    if (build / 'CMakeCache.txt').exists():
        shutil.copy2(build / 'CMakeCache.txt', out / 'CMakeCache.txt')
    samples_file = (out / 'samples.csv').open('w', newline='')
    memory_file = (out / 'device-memory.csv').open('w', newline='')
    samples = csv.writer(samples_file)
    memory = csv.writer(memory_file)
    samples.writerow(['case', 'backend', 'metric', 'trial', 'ms'])
    memory.writerow(['case', 'trial', 'peak_bytes', 'allocated_bytes', 'allocations', 'live_bytes'])
    with (out / 'timings.csv').open('w', newline='') as timing_file, (out / 'errors.csv').open('w', newline='') as error_file:
        timings = csv.writer(timing_file)
        errors = csv.writer(error_file)
        timings.writerow(['case', 'dataset', 'width', 'height', 'exposures', 'levels', 'backend', 'metric', 'median_ms', 'min_ms', 'max_ms'])
        errors.writerow(['case', 'comparison', 'max_abs', 'rmse'])
        for scene_index, (directory, files) in enumerate(scenes):
            for count in sorted(set(args.counts + (args.profile_count if profiling else []))):
                if count > len(files):
                    print(f'Skip {directory.name}, {count} exposures: only {len(files)} available')
                    continue
                selected = select_exposures(files, count)
                for levels in sorted(set(args.levels + (args.profile_levels if profiling else []))):
                    case = f's{scene_index}-{directory.name}-n{count}-l{levels}'
                    case_dir = out / case
                    case_dir.mkdir()
                    metadata['cases'][case] = {'inputs': list(map(str, selected)), 'commands': []}
                    for backend in backends:
                        command = [build / (backend + '_benchmark'), '--levels', levels,
                                   '--warmups', args.warmups, '--trials', args.trials, '--', *selected]
                        log = case_dir / (backend + '.log')
                        metadata['cases'][case]['commands'].append(list(map(str, command)))
                        run(command, log)
                        text = log.read_text()
                        shape = re.search(r'(\d+)x(\d+), (\d+) exposures, (\d+) levels', text)
                        if not shape:
                            raise RuntimeError(f'Missing benchmark metadata: {log}')
                        for line in text.splitlines():
                            sample = re.match(r'^Sample: (.*?) trial=(\d+) ms=([\d.eE+-]+)$', line)
                            if sample:
                                samples.writerow([case, backend, *sample.groups()])
                            allocation = DEVICE_MEMORY.match(line)
                            if allocation:
                                memory.writerow([case, *allocation.groups()])
                            match = TIMING.match(line)
                            if match:
                                timings.writerow([case, directory, shape[1], shape[2], count, levels,
                                                  backend, *match.groups()])
                            match = ERROR.match(line)
                            if match:
                                errors.writerow([case, *match.groups()])
                        samples_file.flush()
                        memory_file.flush()
                        timing_file.flush()
                        error_file.flush()
                        if args.save_images and backend == backends[-1] and (count == 3 or
                                (count == max((c for c in args.counts if c <= len(files)), default=count) and levels == max(args.levels))):
                            run([build / 'exposure_fusion', '--backend', backend, '--levels', levels,
                                 '--output', case_dir / (backend + '.png'), '--', *selected],
                                case_dir / (backend + '-image.log'))
                    if profiling and (args.profile_scope == 'all' or
                                      (count in args.profile_count and levels in args.profile_levels)):
                        metadata['profile_status'].extend(collect(args, build, case_dir, selected,
                                                                   levels, backends, run))
                        (out / 'manifest.json').write_text(json.dumps(metadata, indent=2, default=str))
    metadata['cases'] = {}
    (out / 'manifest.json').write_text(json.dumps(metadata, indent=2, default=str))
    samples_file.close()
    memory_file.close()
    # Preserve distributions and derived throughput rather than only rounded medians.
    groups = {}
    with (out / 'samples.csv').open() as stream:
        for row in csv.DictReader(stream):
            groups.setdefault((row['case'], row['backend'], row['metric']), []).append(float(row['ms']))
    with (out / 'distributions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'backend', 'metric', 'trials', 'mean_ms', 'stddev_ms', 'p50_ms', 'p95_ms'])
        for key, values in groups.items():
            ordered = sorted(values)
            # Nearest-rank p95 is descriptive; ten trials cannot establish tail latency.
            writer.writerow([*key, len(values), statistics.mean(values),
                             statistics.stdev(values) if len(values) > 1 else 0,
                             statistics.median(values), ordered[math.ceil(.95 * len(values)) - 1]])
    with (out / 'timings.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    with (out / 'comparisons.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'cpu_wall_ms', 'cuda_wall_ms', 'speedup', 'cuda_output_megapixels_per_second',
                         'cuda_input_megapixels_per_second'])
        for case in sorted({row['case'] for row in rows}):
            cpu = next((r for r in rows if r['case'] == case and r['metric'] == 'CPU fuse (wall)'), None)
            gpu = next((r for r in rows if r['case'] == case and r['metric'] == 'Fuse incl. transfers (wall)'), None)
            if gpu and float(gpu['median_ms']) > 0:
                duration = float(gpu['median_ms'])
                rate = int(gpu['width']) * int(gpu['height']) / (duration * 1000)
                writer.writerow([case, cpu['median_ms'] if cpu else '', duration,
                                 float(cpu['median_ms']) / duration if cpu else '', rate,
                                 rate * int(gpu['exposures'])])
    if not args.keep_raw:
        compact_results(out)
    print(f'Results: {out}')
    incomplete = [s for s in metadata['profile_status'] if s['status'] != 'ok']
    if incomplete:
        print(f'WARNING: {len(incomplete)} profiling passes unavailable/failed; see manifest.json. Timings retained.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
