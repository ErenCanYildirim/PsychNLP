import pytest
from src.nlp_pipeline.nlp_data_models import InputText, PipelineResults

class TestInputText:

    def test_validate_normal_text(self):
        text = InputText(content="Panic attacks are episodes of intense fear.")
        assert text.validate() is True

    def test_validate_empty_string(self):
        text = InputText(content="")
        assert text.validate() is False

    def test_validate_whitespace_only(self):
        text = InputText(content="   ")
        assert text.validate() is False

    def test_validate_exceeds_max_length(self):
        text = InputText(content="a" * 2001)
        assert text.validate() is False

    def test_validate_at_max_length(self):
        text = InputText(content="a" * 2000)
        assert text.validate() is True

    def test_validate_custom_max_length(self):
        text = InputText(content="short", max_length=3)
        assert text.validate() is False

    def test_strip(self):
        text = InputText(content="  hello world  ")
        assert text.strip() == "hello world"

class TestPipelineResults:

    def test_to_dict_excludes_doc(self):
        results = PipelineResults(
            raw_text="test",
            normalized_text="test",
            tokens=[],
            num_tokens=0,
            pos_tags=[],
            entities=[],
            num_entities=0,
            dependencies=[],
            sentences=[],
            lemmas=[],
            filtered_tokens=[],
            num_stopwords_removed=0,
            doc=None
        )
        d = results.to_dict()
        assert 'doc' not in d
        assert d['raw_text'] == "test"