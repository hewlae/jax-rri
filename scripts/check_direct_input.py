"""Check the direct-input CLI with a short run against the prepared rectangle case.

Run from the repository root with `uv run --locked python scripts/check_direct_input.py`.
Set RRI_DATA_ROOT to the external verification data directory first. The official
rectangle input is prepared using the verification workflow.
Results are created under RRI_DATA_ROOT/diagnostics; the
original and prior evidence are never modified.
"""

from argparse import Namespace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from rri.runtime import configure_jax

configure_jax()

import rri.verification.simulation.execution as verification_run
import rri.execution as execution
from rri.casefiles import validate_case
from rri.verification.cases.official import prepare
from rri.paths import require_data


PROJECT = Path(__file__).resolve().parents[1]


def cli(args, cwd, *, env=None):
    result = subprocess.run(args, cwd=cwd, text=True, capture_output=True, env=env)
    print('COMMAND', args, 'RETURN', result.returncode, flush=True)
    print(result.stdout, result.stderr, flush=True)
    return result


def change_lines(path, changes):
    lines = path.read_text().splitlines()
    for line, value in changes.items():
        lines[line - 1] = value
    path.write_text('\n'.join(lines) + '\n')


def snapshot(files):
    return {
        str(path): (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in files
    }


def check_live_outputs(case):
    storage = case / 'out/storage.dat'
    hydro = case / 'hydro.txt'
    stage = case / 'hydro_hr.txt'
    seen = []
    trajectory = execution.trajectory

    def observe(state, steps, *args):
        step = int(steps[0])
        assert len(storage.read_bytes().splitlines()) == step + 1
        assert len(hydro.read_bytes().splitlines()) == len(stage.read_bytes().splitlines()) == step // 6
        assert (case / 'out/hs_000001.out').exists() == (step >= 6)
        assert not (case / 'out/hs_000002.out').exists()
        seen.append(storage.stat().st_ino)
        if step == 6:
            raise InterruptedError('stop after the first snapshot')
        return trajectory(state, steps, *args)

    with patch.object(execution, 'DIRECT_OUTPUT_BATCH_STEPS', 2), patch.object(execution, 'trajectory', observe):
        try:
            execution.run_input(case / 'RRI_Input.txt', overwrite=False)
        except InterruptedError:
            pass
        else:
            raise AssertionError('Expected a run interrupted after the first snapshot')
    assert len(seen) == 4 and set(seen) == {storage.stat().st_ino}
    assert len(storage.read_bytes().splitlines()) == 7
    assert (case / 'out/hs_000001.out').is_file()
    assert not list(case.glob('rri-output-*'))


def main():
    base = require_data()
    original = prepare(base, 'rectangle') / 'input'
    (base / 'diagnostics').mkdir(exist_ok=True)
    test = Path(tempfile.mkdtemp(prefix='input-ux-', dir=base / 'diagnostics'))
    case = test / 'case'
    source = test / 'source'
    shared = test / 'shared'
    shutil.copytree(original, source)
    change_lines(source / 'RRI_Input.txt', {10: '2 # lasth', 13: '2 # outnum'})
    prepared = prepare(base, 'input-ux-check', source=source, changes={})
    shutil.copytree(source, case)
    shared.mkdir()
    shutil.copy2(case / 'rain/rain.dat', shared / 'rain.dat')
    control = case / 'RRI_Input.txt'
    change_lines(control, {3: '../shared/rain.dat'})

    try:
        validate_case(case)
    except ValueError as error:
        assert 'escapes the case root' in str(error)
    else:
        raise AssertionError('The registered-case loader accepted an external file')

    unsupported = test / 'unsupported'
    shutil.copytree(case, unsupported)
    change_lines(unsupported / 'RRI_Input.txt', {74: '1'})
    rejected = cli(['uv', 'run', '--locked', 'rri', 'run', str(unsupported / 'RRI_Input.txt')], PROJECT)
    assert rejected.returncode == 2 and 'does not support evapotranspiration' in rejected.stderr

    live_case = test / 'live'
    shutil.copytree(case, live_case)
    check_live_outputs(live_case)

    files = [path for root in (case, shared) for path in root.rglob('*') if path.is_file()]
    before = snapshot(files)
    # Run from the case directory with deliberately unusable verification roots.
    environment = os.environ | {'RRI_DATA_ROOT': str(test / 'missing-data'),
                                'RRI_UPSTREAM_ROOT': str(test / 'missing-upstream')}
    removed_option = cli(['uv', 'run', '--locked', 'rri', 'run', str(control),
                          '--output', str(test / 'unexpected-record')], PROJECT, env=environment)
    assert removed_option.returncode == 2 and 'unrecognized arguments' in removed_option.stderr
    assert not (test / 'unexpected-record').exists()
    first = cli(['uv', 'run', '--locked', '--project', str(PROJECT), 'rri', 'run'], case, env=environment)
    assert first.returncode == 0
    assert not list(case.glob('rri-output-*'))
    assert not list(case.rglob('*.npz'))
    assert not (test / 'missing-data').exists()
    outputs = sorted((case / 'out').glob('*')) + [case / 'hydro.txt', case / 'hydro_hr.txt']
    assert outputs and all(path.is_file() for path in outputs)
    expected = {path: path.read_bytes() for path in outputs}
    generated = {path for path in case.rglob('*') if path.is_file()} - {Path(path) for path in before}
    assert generated == set(outputs), generated - set(outputs)
    unrelated = case / 'out/keep.txt'
    unrelated.write_bytes(b'other result')
    for path in outputs:
        path.write_bytes(b'previous result')
    previous = snapshot([*outputs, unrelated])
    protected = cli(['uv', 'run', '--locked', 'rri', 'run', str(control), '--no-overwrite'], PROJECT, env=environment)
    assert protected.returncode == 2 and 'Output exists' in protected.stderr
    assert previous == snapshot([*outputs, unrelated])
    second = cli(['uv', 'run', '--locked', 'rri', 'run', str(control)], PROJECT, env=environment)
    assert second.returncode == 0
    assert expected == {path: path.read_bytes() for path in outputs}
    assert snapshot([unrelated])[str(unrelated)] == previous[str(unrelated)]
    assert before == snapshot(files)
    assert not list(case.glob('rri-output-*'))

    # A product-only package must not need a project checkout, lock file,
    # verification namespace, or the verification data-root configuration.
    isolated = test / 'isolated-runtime'
    isolated.mkdir()
    shutil.copytree(PROJECT / 'rri', isolated / 'rri',
                    ignore=shutil.ignore_patterns('verification', '__pycache__', '*.pyc'))
    isolated_case = test / 'isolated-case'
    shutil.copytree(source, isolated_case)
    isolated_before = snapshot(path for path in isolated_case.rglob('*') if path.is_file())
    isolated_env = environment | {'PYTHONPATH': str(isolated), 'PYTHONNOUSERSITE': '1',
                                  'PYTHONDONTWRITEBYTECODE': '1'}
    module_check = cli([sys.executable, '-B', '-c',
                        'import pathlib,rri; print(pathlib.Path(rri.__file__).resolve())'],
                       isolated_case, env=isolated_env)
    assert module_check.returncode == 0
    assert Path(module_check.stdout.strip()) == (isolated / 'rri/__init__.py').resolve()
    detached = cli([sys.executable, '-B', '-m', 'rri', 'run'], isolated_case, env=isolated_env)
    assert detached.returncode == 0
    assert not (isolated / 'pyproject.toml').exists() and not (isolated / 'uv.lock').exists()
    assert not (isolated / 'rri/verification').exists()
    isolated_generated = {path for path in isolated_case.rglob('*') if path.is_file()} - {
        Path(path) for path in isolated_before}
    isolated_expected = {isolated_case / path.relative_to(case) for path in outputs}
    assert isolated_generated == isolated_expected
    assert isolated_before == snapshot(Path(path) for path in isolated_before)
    assert all((isolated_case / path.relative_to(case)).read_bytes() == content
               for path, content in expected.items())

    # Verification keeps recorded outputs and calls the same numerical execution.
    args = Namespace(resume=None, epsilon=None, max_attempts=None, absolute_error=None,
                     step_scale=None, river_average=None, river_flux_tolerance=None, fortran=None)
    with patch.object(verification_run, 'prepare', lambda data, name: prepared):
        recorded = verification_run.run_case(base, 'input-ux-check', args)
    for index in (1, 2):
        with np.load(recorded / f'snapshot-{index:06d}.npz') as frame:
            observed = np.loadtxt(case / 'out' / f'hs_{index:06d}.out', ndmin=2)
            assert np.allclose(frame['hs'], observed, atol=5.1e-6, rtol=0)
    assert (recorded / 'series.npz').is_file()
    assert list(recorded.glob('checkpoint-*.npz'))
    visual = cli(['uv', 'run', '--locked', 'python', 'scripts/visualize_hs.py',
                  str(case), str(case / 'out'), '--png-dir', str(test / 'png')], PROJECT)
    assert visual.returncode == 0

    summary = {
        'source': str(original), 'prepared': str(prepared), 'case': str(case),
        'verification_run': str(recorded), 'visualization': str(test / 'png'),
        'input_hashes_and_mtimes_unchanged': True, 'legacy_external_input_rejected': True,
        'unsupported_evapotranspiration_rejected': True,
        'snapshot_text_matches_verification_npz': True, 'no_direct_record': True,
        'independent_of_verification_roots': True, 'isolated_product_package': True,
        'removed_direct_record_option_rejected': True,
        'live_outputs_verified': True,
        'default_overwrite_verified': True, 'no_overwrite_verified': True,
    }
    (test / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('PASS direct-input checks', flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
