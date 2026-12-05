"""Run one fixed-configuration seed, then evaluate it, in the current terminal."""
import argparse
import json
import os
import subprocess
from run_remaining_seeds import ROOT, commands, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=[0, 1])
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    config = json.loads((ROOT/'runs/full_seed42/config.json').read_text())
    if digest(ROOT/config['cache']/'manifest.json') != config['manifest_sha256']:
        raise ValueError('Feature cache differs from the reference run')
    for name, expected in config['source_sha256'].items():
        if digest(ROOT/'factorvae'/name) != expected:
            raise ValueError(f'Source differs from the reference run: {name}')
    for suffix in ('', '_test'):
        path = ROOT/f'runs/full_seed{args.seed}{suffix}'
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}; inspect before restarting')
    for command in commands(config, args.seed, args.device):
        print(' '.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
