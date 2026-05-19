FORBIDDEN_TERMS = [
    "menopause", "estrogen", "supplement", "pharmaceutical",
    "medical", "health", "wellness", "clinical", "therapy"
]

def test_no_medical_terms_in_html(index_html):
    content_lower = index_html.lower()
    for term in FORBIDDEN_TERMS:
        assert term not in content_lower, f"Forbidden term '{term}' found in index.html"
