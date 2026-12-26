import pytest

from fretisland.manifest import fingerprint, seal, verify


def test_manifest_covers_new_removed_and_changed_files(tmp_path):
    folder = tmp_path / "run"
    sub = folder / "blocks"
    sub.mkdir(parents=True)
    first = sub / "data.bin"
    second = folder / "record.json"
    first.write_bytes(bytes(range(256)))
    manifest = tmp_path / "lock.json"
    result = seal(folder, manifest)
    assert verify(folder, manifest) == result == dict(files=1, sha256=fingerprint(manifest))
    with pytest.raises(FileExistsError):
        seal(folder, manifest)
    second.write_bytes(b"{}")
    with pytest.raises(ValueError, match="record.json"):
        verify(folder, manifest)
    first.write_bytes(b"new")
    with pytest.raises(ValueError, match="blocks/data.bin"):
        verify(folder, manifest)
    first.unlink()
    with pytest.raises(ValueError, match="blocks/data.bin"):
        verify(folder, manifest)
    with pytest.raises(ValueError, match="outside"):
        seal(folder, folder / "manifest.json")
