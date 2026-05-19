def test_builder_version_matches(web_spec):
    assert "builder_version" in web_spec, "builder_version missing from web spec"
    assert web_spec["builder_version"] == "v1.0.0", f"Expected v1.0.0, got {web_spec['builder_version']}"
