def test_entity_name_pure(identity_stack):
    assert identity_stack["entity_name"] == "The Ogen Complex"
    assert identity_stack["title"] == "The Ogen Complex"
    assert identity_stack["og_title"] == "The Ogen Complex"

def test_explicit_non_biological(identity_stack):
    desc = identity_stack["explicit_non_biological"].lower()
    assert "nothing biological" in desc, f"Missing 'nothing biological', got: {desc}"

def test_no_tagline_in_title(identity_stack):
    title = identity_stack["title"]
    separators = ["|", "-", "–", "—"]
    for sep in separators:
        assert sep not in title, f"Title contains separator '{sep}': {title}"
