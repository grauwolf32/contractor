"""Real filesystem modes must survive the installer's private process umask."""

import importlib.util
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class InstallerPermissions(unittest.TestCase):
    def test_fresh_install_and_replay_keep_metadata_readable_and_keys_private(self):
        source = Path(__file__).with_name('install.py')
        spec = importlib.util.spec_from_file_location('vpn_install', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            metadata = base / 'metadata'
            helper = base / 'libexec/contractor-http-vpn'
            sudoers = base / 'sudoers'
            sudoers.mkdir()
            profile = base / 'input.ovpn'
            profile.write_text('client\ndev tun\nproto udp\nremote vpn.example.test 1194\n'
                               'remote-cert-tls server\n<ca>\nCA\n</ca>\n'
                               '<cert>\nCERT\n</cert>\n<key>\nPRIVATE\n</key>\n')

            def paths(value):
                path = Path(value)
                if path == Path('/etc/contractor-http-vpn'):
                    return metadata
                if path == Path('/usr/local/libexec/contractor-http-vpn'):
                    return helper
                if path.parent == Path('/etc/sudoers.d'):
                    return sudoers / path.name
                return path

            argv = ['install', '--profile', str(profile), '--runtime-user', 'test-runtime',
                    '--name', 'lab', '--origin', 'http://10.129.1.2',
                    '--address-range', '10.129.1.2/32']
            previous = os.umask(0o077)
            try:
                with patch.object(module, 'Path', paths), patch.object(sys, 'argv', argv), \
                     patch.object(module.os, 'geteuid', return_value=0), \
                     patch.object(module.os, 'chown'), \
                     patch.object(module.pwd, 'getpwnam', return_value=SimpleNamespace(pw_uid=999)), \
                     patch.object(module.subprocess, 'run'):
                    for _ in range(2):
                        module.main()
                        self.assertEqual(stat.S_IMODE(metadata.stat().st_mode), 0o755)
                        self.assertEqual(stat.S_IMODE(helper.parent.stat().st_mode), 0o755)
                        self.assertEqual(stat.S_IMODE(helper.stat().st_mode), 0o755)
                        self.assertEqual(stat.S_IMODE((metadata / 'lab.json').stat().st_mode), 0o644)
                        self.assertEqual(stat.S_IMODE((metadata / 'secrets').stat().st_mode), 0o700)
                        self.assertEqual(stat.S_IMODE((metadata / 'secrets/lab.ovpn').stat().st_mode), 0o600)
            finally:
                os.umask(previous)


if __name__ == '__main__':
    unittest.main()
