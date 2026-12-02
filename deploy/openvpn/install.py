#!/usr/bin/env python3
"""Install the sealed local VPN owner; run explicitly as the Linux operator."""

import argparse
import importlib.util
import json
import os
import pwd
import re
import subprocess
from pathlib import Path


def write_once(path, data, mode):
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError('existing operator identity has different content')
    else:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
        with os.fdopen(fd, 'wb') as output:
            output.write(data)
    os.chmod(path, mode)
    os.chown(path, 0, 0)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--runtime-user', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--origin', action='append', required=True)
    p.add_argument('--address-range', action='append', required=True)
    p.add_argument('--alias', action='append', default=[])
    args = p.parse_args()
    if os.geteuid() != 0 or not re.fullmatch(r'[a-z][a-z0-9-]{0,62}', args.name):
        p.error('requires root and a valid operator profile name')
    user = pwd.getpwnam(args.runtime_user)
    if user.pw_uid == 0 or not re.fullmatch(r'[a-z_][a-z0-9_-]*', args.runtime_user):
        p.error('requires an unprivileged Runtime user')
    source = Path(__file__).resolve().parents[2] / 'runtime/src/contractor_runtime/vpn/owner.py'
    spec = importlib.util.spec_from_file_location('owner', source)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    with args.profile.open("rb") as source_profile:
        profile = owner.validate_profile(source_profile.read(owner.MAX_PROFILE_BYTES + 1))
    root = Path('/etc/contractor-http-vpn')
    root.mkdir(mode=0o755, exist_ok=True)
    root.chmod(0o755)
    secrets = root / 'secrets'
    secrets.mkdir(mode=0o700, exist_ok=True)
    profile_path = secrets / (args.name + '.ovpn')
    aliases = {}
    for pair in args.alias:
        host, address = pair.split('=', 1)
        if host in aliases:
            p.error('duplicate alias')
        aliases[host] = address
    value = {'version': 1, 'runtimeUid': user.pw_uid, 'profile': str(profile_path),
             'origins': args.origin, 'addressRanges': args.address_range, 'aliases': aliases}
    owner.Config(value)
    config = root / (args.name + '.json')
    helper = Path('/usr/local/libexec/contractor-http-vpn')
    helper.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    helper.parent.chmod(0o755)
    # Helper source is versioned code, updated by this explicit deployment action.
    temporary = helper.with_suffix('.new')
    temporary.write_bytes(source.read_bytes())
    os.chown(temporary, 0, 0)
    temporary.chmod(0o755)
    temporary.replace(helper)
    write_once(profile_path, profile, 0o600)
    write_once(config, (json.dumps(value, indent=2) + '\n').encode(), 0o644)
    rule = (f'{args.runtime_user} ALL=(root) NOPASSWD: {helper} --config {config} '
            f'--allocation * --runtime-pid * probe, {helper} --config {config} --allocation * --runtime-pid * serve, '
            f'{helper} --config {config} --allocation * --runtime-pid * close\n')
    sudoers = Path('/etc/sudoers.d/contractor-http-vpn-' + args.name)
    temporary = sudoers.with_suffix('.new')
    temporary.write_text(rule)
    temporary.chmod(0o440)
    subprocess.run(['/usr/sbin/visudo', '-cf', str(temporary)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    temporary.replace(sudoers)
    print(json.dumps({'config': str(config), 'runtimeUid': user.pw_uid}))


if __name__ == '__main__':
    main()
