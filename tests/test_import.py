import cenir

def test_version():
    assert isinstance(cenir.__version__, str)
    assert cenir.__version__
