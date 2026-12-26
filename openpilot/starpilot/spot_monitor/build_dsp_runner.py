"""Build on AGNOS ARM64 with clang++; optional --headers points to SNPE 1.61 include/."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


REVISION = '8b4ddc987ffe67e1a45b118996ad0c2d1c2999d7'


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--headers', type=Path)
  parser.add_argument('--assets', type=Path, required=True)
  parser.add_argument('--tracker', action='store_true', help="build the car tracker's runner instead")
  args = parser.parse_args()
  name, manifest_name = ('tracker_runner', 'tracker.json') if args.tracker else ('dsp_runner', 'runtime.json')
  source = Path(__file__).with_name(f'{name}.cc')
  with tempfile.TemporaryDirectory() as scratch:
    include = args.headers
    if include is None:
      include = Path(scratch) / 'include'
      prefix = 'third_party/snpe/include/'
      paths = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', REVISION, prefix], text=True).splitlines()
      if not paths:
        raise RuntimeError('Pinned SNPE headers missing; provide --headers')
      for path in paths:
        dest = include / path.removeprefix(prefix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(subprocess.check_output(['git', 'show', f'{REVISION}:{path}']))
    output = args.assets / name
    subprocess.run([os.getenv('CXX', 'clang++'), '-O2', '-std=c++14', '-Wall', '-Wextra', '-Werror',
                    '-isystem', str(include), str(source), f'-L{args.assets}', '-lSNPE', '-ldl', '-o', str(output)], check=True)
    # The tracker uses V-ASM's libraries and listener, which runtime.json covers.
    files = [output, args.assets / 'tracker.dlc'] if args.tracker else [output, *sorted(args.assets.glob('*.so'))]
    manifest = {'snpe_version': '1.61.0.3358', 'headers_revision': REVISION,
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (args.assets / manifest_name).write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
  main()
