"""Shell launchers must work without activating the project environment."""
import os
from pathlib import Path
import shutil
import subprocess


def test_serve_finds_venv_tools_without_activation(tmp_path):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    root = Path(__file__).resolve().parents[1]
    shutil.copy(root / 'scripts/serve.sh', scripts / 'serve.sh')
    binary = tmp_path / '.venv/bin'
    binary.mkdir(parents=True)
    for name, script in {
        'ninja': '#!/usr/bin/env bash\nexit 0\n',
        'flashspec-qwen-38fn': '#!/usr/bin/env bash\ncommand -v ninja\n',
    }.items():
        path = binary / name
        path.write_text(script)
        path.chmod(0o755)
    result = subprocess.run(['bash', str(scripts / 'serve.sh'), 'unified'],
                            env={'PATH': os.defpath}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(binary / 'ninja')
