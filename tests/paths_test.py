from file_reader import get_paths

def test_get_paths_finds_wav_recursively(tmp_path):
    (tmp_path / "a.wav").touch()
    (tmp_path / "b.mp3").touch()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.wav").touch()

    result = get_paths(str(tmp_path), "wav")

    assert len(result) == 2
    assert any("c.wav" in p for p in result)