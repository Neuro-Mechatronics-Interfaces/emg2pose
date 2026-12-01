import importlib.util
import hashlib
from pathlib import Path
from zipfile import ZipFile
import pytest

spec=importlib.util.spec_from_file_location('setup_resources',Path(__file__).resolve().parents[1]/'scripts/setup_resources.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def test_verify_and_copy(tmp_path):
    src=tmp_path/'src';src.write_bytes(b'abc')
    asset={'size_bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest()}
    assert r.verify(src,asset)=='sha256'
    dst=tmp_path/'other'/'dst';r.copy_verified(src,dst,asset);r.copy_verified(src,dst,asset)
    assert dst.read_bytes()==b'abc'
    dst.write_bytes(b'xyz')
    with pytest.raises(ValueError):r.copy_verified(src,dst,asset)


def test_safe_extract(tmp_path):
    archive=tmp_path/'ok.zip'
    with ZipFile(archive,'w') as z:z.writestr('model/a.xml','test')
    dest=tmp_path/'out';r.safe_extract(archive,dest);assert (dest/'model/a.xml').read_text()=='test'
    with pytest.raises(FileExistsError):r.safe_extract(archive,dest)
    archive=tmp_path/'bad.zip'
    with ZipFile(archive,'w') as z:z.writestr('../outside','bad')
    with pytest.raises(ValueError):r.safe_extract(archive,tmp_path/'bad')
    assert not (tmp_path/'outside').exists()
