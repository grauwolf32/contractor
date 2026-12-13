"""Run the explicit real-network suite and reject empty or skipped selection."""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if sys.platform != 'linux' or os.geteuid() != 0:
    raise SystemExit('OpenVPN integration gate requires explicitly provisioned Linux root/TUN')
report = root / '.local/openvpn-linux.xml'
report.parent.mkdir(mode=0o700, exist_ok=True)
result = subprocess.run([sys.executable, '-m', 'pytest', '-q',
                         'runtime/tests/test_vpn_linux.py', 'runtime/tests/test_vpn_controlled_linux.py',
                         '--junitxml=' + str(report)],
                        cwd=root, check=False)
if result.returncode:
    raise SystemExit(result.returncode)
cases = list(ET.parse(report).getroot().iter('testcase'))
if len(cases) < 14 or any(c.find(tag) is not None for c in cases
                         for tag in ('skipped', 'failure', 'error')):
    raise SystemExit('OpenVPN gate needs a nonempty complete selection with zero skips')
print(f'OpenVPN Linux conformance: {len(cases)} passed, 0 skipped')
