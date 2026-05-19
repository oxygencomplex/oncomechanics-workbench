import pytest
import json
from pathlib import Path

@pytest.fixture
def template_root():
    return Path(__file__).parent.parent / "canonical-packet-template"

@pytest.fixture
def identity_stack(template_root):
    path = template_root / "identity_stack.json"
    with open(path, encoding='utf-8-sig') as f:
        return json.load(f)

@pytest.fixture
def web_spec(template_root):
    path = template_root / "web-deployment-spec.json"
    with open(path, encoding='utf-8-sig') as f:
        return json.load(f)

@pytest.fixture
def index_html(template_root):
    path = template_root / "site" / "index.html"
    return path.read_text(encoding='utf-8-sig')
