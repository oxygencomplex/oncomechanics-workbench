MAX_SIZE_MB = 100

def test_no_large_files(template_root):
    for file in template_root.rglob("*"):
        if file.is_file():
            size_mb = file.stat().st_size / (1024 * 1024)
            assert size_mb < MAX_SIZE_MB, f"{file.relative_to(template_root)} exceeds {MAX_SIZE_MB} MB"
