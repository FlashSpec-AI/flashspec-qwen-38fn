"""Verify failure log retention using a fake server, without network or GPU access."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize('keep', [None, '0', '1'])
def test_smoke_failure_log_retention(tmp_path, keep):
    scripts = tmp_path / 'project/scripts'
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / 'scripts/smoke_test.sh'
    shutil.copy(source, scripts / 'smoke_test.sh')
    serve = scripts / 'serve.sh'
    serve.write_text('#!/usr/bin/env bash\n[ "${PATH%%:*}" = "$EXPECTED_BIN" ] || exit 99\necho calibration-failed\nexit 42\n')
    serve.chmod(0o755)
    commands = tmp_path / 'commands'
    commands.mkdir()
    for name in ['curl', 'sleep']:
        command = commands / name
        command.write_text('#!/usr/bin/env bash\nexit 1\n' if name == 'curl' else '#!/usr/bin/env bash\nexit 0\n')
        command.chmod(0o755)
    mktemp = commands / 'mktemp'
    mktemp.write_text('''#!/usr/bin/env bash
mkdir "$TMPDIR/run"
echo "$TMPDIR/run"
''')
    mktemp.chmod(0o755)
    logs = tmp_path / 'logs'
    logs.mkdir()
    env = dict(os.environ, TMPDIR=str(logs), PATH=str(commands) + os.pathsep + os.defpath)
    env['EXPECTED_BIN'] = str(scripts.parent / '.venv/bin')
    env.pop('KEEP_SMOKE_LOGS', None)
    if keep is not None:
        env['KEEP_SMOKE_LOGS'] = keep
    result = subprocess.run(['bash', str(scripts / 'smoke_test.sh')], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert 'calibration-failed' in result.stderr
    retained = list(logs.iterdir())
    if keep == '1':
        assert len(retained) == 1, (result.stdout, result.stderr)
        path = retained[0] / 'server.log'
        assert path.read_text().strip() == 'calibration-failed'
        assert str(path) in result.stdout
    else:
        assert not retained
