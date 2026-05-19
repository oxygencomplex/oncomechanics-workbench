import json
import jsonschema
from pathlib import Path

def test_identity_stack_schema(template_root):
    with open(template_root / "identity_stack.json", encoding='utf-8-sig') as f:
        data = json.load(f)
    schema_path = Path(__file__).parent.parent / "schemas" / "identity_stack_schema.json"
    with open(schema_path, encoding='utf-8-sig') as f:
        schema = json.load(f)
    jsonschema.validate(data, schema)

def test_web_spec_schema(template_root):
    with open(template_root / "web-deployment-spec.json", encoding='utf-8-sig') as f:
        data = json.load(f)
    schema_path = Path(__file__).parent.parent / "schemas" / "web_deployment_spec_schema.json"
    with open(schema_path, encoding='utf-8-sig') as f:
        schema = json.load(f)
    jsonschema.validate(data, schema)
