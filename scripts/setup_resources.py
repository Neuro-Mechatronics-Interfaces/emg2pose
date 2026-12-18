"""Stage third-party research resources outside Git, using pinned upstream revisions.
Default is a dry run; does not install or execute third-party packages.
"""
import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

MANIFEST = Path(__file__).resolve().parents[1] / 'models/manifests/resources.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(path, asset):
    if not path.is_file() or path.stat().st_size != asset['size_bytes']:
        raise ValueError(f'Missing or wrong-size resource: {path}')
    expected = asset.get('sha256')
    if expected and digest(path) != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    return 'sha256' if expected else 'size only'


def safe_extract(archive, dest):
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(archive) as z:
        for item in z.infolist():
            path = Path(item.filename.replace('\\', '/'))
            if path.is_absolute() or '..' in path.parts or ':' in item.filename or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f'Unsafe archive member: {item.filename}')
        if z.testzip() is not None:
            raise ValueError('ZIP CRC check failed')
        dest.mkdir(parents=True)
        z.extractall(dest)


def copy_verified(src, dest, asset):
    if dest.exists():
        verify(dest, asset)
        if digest(src) != digest(dest):
            raise ValueError(f'Existing destination differs: {dest}')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        shutil.copyfile(src, stage)
        verify(stage, asset)
        if digest(src) != digest(stage):
            raise ValueError(f'Copy verification failed: {dest}')
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)


def clone_pinned(root, repo):
    dest = root / repo['directory']
    if dest.exists():
        commit = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
        remote = subprocess.check_output(['git', '-C', str(dest), 'remote', 'get-url', 'origin'], text=True).strip()
        if commit != repo['commit'] or remote != repo['url']:
            raise ValueError(f'Existing checkout differs from manifest: {dest}')
        return dest
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / 'checkout'
        subprocess.run(['git', 'init', str(stage)], check=True)
        subprocess.run(['git', '-C', str(stage), 'remote', 'add', 'origin', repo['url']], check=True)
        subprocess.run(['git', '-C', str(stage), 'fetch', '--depth', '1', 'origin', repo['commit']], check=True)
        subprocess.run(['git', '-C', str(stage), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
        if subprocess.check_output(['git', '-C', str(stage), 'rev-parse', 'HEAD'], text=True).strip() != repo['commit']:
            raise ValueError('Unexpected checkout revision')
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resources-root', type=Path, required=True, help='External_Resources outside the pose-studio repository')
    p.add_argument('--execute', action='store_true', help='Clone pinned repositories and stage verified assets')
    p.add_argument('--only', nargs='+', help='Repository directory names to stage (default: all)')
    args = p.parse_args()
    root = args.resources_root.resolve()
    package_root = MANIFEST.parents[2]
    if root == package_root or package_root in root.parents:
        p.error('resources root must be outside the pose-studio repository')
    manifest = json.loads(MANIFEST.read_text())
    repos = manifest['repositories']
    if args.only:
        unknown = set(args.only) - {r['directory'] for r in repos}
        if unknown:
            p.error(f'Unknown resources: {sorted(unknown)}')
        repos = [r for r in repos if r['directory'] in args.only]
    failures = []
    for r in repos:
        print(f"{r['directory']}: {r['commit']} -> {root/'upstream'/r['directory']}")
        if args.execute:
            try:
                clone_pinned(root/'upstream', r)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                failures.append(str(exc))
    src = root/'NeuroMotion'
    nm = root/'upstream'/'NeuroMotion'
    for asset in manifest['neuromotion_assets']:
        try:
            print(f"{asset['name']}: {verify(src/asset['name'],asset)} verified")
        except ValueError as exc:
            failures.append(str(exc))
    if args.execute and nm.is_dir() and (not args.only or 'NeuroMotion' in args.only):
        # Upstream README specifies NeuroMotion/MSKlib/models and top-level ckp.
        assets = {a['name']: a for a in manifest['neuromotion_assets']}
        try:
            for name in ['model_linear.pth','model_logistic.pth','muap_example.pkl']:
                verify(src/name, assets[name]); copy_verified(src/name,nm/'ckp'/name,assets[name])
            target = nm/'NeuroMotion'/'MSKlib'/'models'
            verify(src/'poses.csv',assets['poses.csv']); copy_verified(src/'poses.csv',target/'poses.csv',assets['poses.csv'])
            name = 'ARMS_Wrist_Hand_Model_4.3.zip'; verify(src/name,assets[name]); target.mkdir(parents=True,exist_ok=True)
            # Extract outside the target until CRC and expected entry point are verified.
            with tempfile.TemporaryDirectory(dir=target) as tmp:
                stage=Path(tmp)/'extract'; safe_extract(src/name,stage)
                folder=stage/'ARMS_Wrist_Hand_Model_4.3'; model=folder/'Hand_Wrist_Model_for_development.osim'
                if not model.is_file(): raise ValueError('Expected OpenSim model missing')
                dest=target/folder.name
                if not dest.exists(): folder.rename(dest)
                else:
                    for f in folder.rglob('*'):
                        if f.is_file():
                            other=dest/f.relative_to(folder)
                            if not other.is_file() or digest(other)!=digest(f): raise ValueError(f'Existing ARMS resource differs: {other}')
        except (OSError,ValueError) as exc:
            failures.append(str(exc))
    for failure in failures:
        print('NOT READY:',failure)
    print('Dry run only' if not args.execute else 'Staging finished; runtime installation and validation are separate.')
    return int(bool(failures))

if __name__ == '__main__':
    raise SystemExit(main())
