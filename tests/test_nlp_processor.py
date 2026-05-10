import pytest
from src.nlp_pipeline.nlp_processor import PipelineExecutor
from src.nlp_pipeline.nlp_data_models import InputText, PipelineResults


@pytest.fixture(scope="module")
def executor():
    return PipelineExecutor()


@pytest.fixture(scope="module")
def sample_results(executor):
    text = "Panic attacks are discrete episodes of intense fear or discomfort, accompanied by physical and cognitive symptoms."
    return executor.execute_pipeline(text)

class TestPipelineExecutor:

    def test_returns_pipeline_results(self, sample_results):
        assert isinstance(sample_results, PipelineResults)

    def test_raw_text_preserved(self, executor):
        text = "Some clinical text."
        results = executor.execute_pipeline(text)
        assert results.raw_text == text 

    def test_tokens_not_empty(self, sample_results):
        assert sample_results.num_tokens > 0
        assert len(sample_results.tokens) == sample_results.num_tokens

    def test_token_structure(self, sample_results):
        token = sample_results.tokens[0]
        assert 'text' in token
        assert 'index' in token
        assert 'is_alpha' in token

    def test_pos_tags_match_tokens(self, sample_results):
        assert len(sample_results.pos_tags) == sample_results.num_tokens

    def test_pos_tag_structure(self, sample_results):
        tag = sample_results.pos_tags[0]
        assert 'text' in tag
        assert 'pos' in tag
        assert 'tag' in tag
        assert 'description' in tag

    def test_sentences_detected(self, sample_results):
        assert len(sample_results.sentences) >= 1

    def test_dependencies_not_empty(self, sample_results):
        assert len(sample_results.dependencies) > 0

    def test_dependency_structure(self, sample_results):
        dep = sample_results.dependencies[0]
        assert 'token' in dep
        assert 'dep' in dep
        assert 'head' in dep

    def test_lemmas_match_tokens(self, sample_results):
        assert len(sample_results.lemmas) == sample_results.num_tokens

    def test_lemma_structure(self, sample_results):
        lemma = sample_results.lemmas[0]
        assert 'text' in lemma
        assert 'lemma' in lemma
        assert 'changed' in lemma

    def test_stopwords_removed(self, sample_results):
        assert sample_results.num_stopwords_removed > 0
        assert len(sample_results.filtered_tokens) < sample_results.num_tokens

    def test_doc_object_available(self, sample_results):
        assert sample_results.doc is not None



class TestNormalization:

    def test_collapses_whitespace(self, executor):
        results = executor.execute_pipeline("panic   attacks   are    common")
        assert "  " not in results.normalized_text

    def test_strips_leading_trailing(self, executor):
        results = executor.execute_pipeline("  some text  ")
        assert not results.normalized_text.startswith(" ")
        assert not results.normalized_text.endswith(" ")


class TestInputTextIntegration:

    def test_rejects_empty_input_text(self, executor):
        text = InputText(content="")
        with pytest.raises(ValueError):
            executor.execute_pipeline(text)


class TestGetStatistics:

    def test_statistics_keys(self, executor, sample_results):
        stats = executor.get_statistics(sample_results)
        assert 'total_tokens' in stats
        assert 'total_entities' in stats
        assert 'total_sentences' in stats
        assert 'stopwords_removed' in stats
        assert 'stopword_percentage' in stats
        assert 'entity_density' in stats

    def test_statistics_values_consistent(self, executor, sample_results):
        stats = executor.get_statistics(sample_results)
        assert stats['total_tokens'] == sample_results.num_tokens
        assert stats['total_entities'] == sample_results.num_entities