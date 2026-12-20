from superconductor_tc import __version__, config


def test_version_is_set():
    assert __version__.count(".") == 2


def test_paths_point_inside_repository():
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()
    assert config.RAW_DIR.is_relative_to(config.PROJECT_ROOT)
