import pytest
from rdflib import Graph, RDF, RDFS, Literal, URIRef
from src.rdf_generator.rdf_generator import RDFGenerator
from src.nlp_pipeline.nlp_processor import PipelineExecutor


@pytest.fixture(scope="module")
def executor():
    return PipelineExecutor()


@pytest.fixture(scope="module")
def generator():
    return RDFGenerator()

@pytest.fixture(scope="module")
def sample_graph(executor, generator):
    text = "Panic attacks are discrete episodes of intense fear or discomfort, accompanied by physical and cognitive symptoms, as listed in the DSM-5 panic attack checklist."
    results = executor.execute_pipeline(text)
    return generator.generate_rdf(results)

class TestRDFGenerator:

    def test_returns_rdflib_graph(self, sample_graph):
        assert isinstance(sample_graph, Graph)

    def test_graph_not_empty(self, sample_graph):
        assert len(sample_graph) > 0

    def test_entities_have_types(self, sample_graph, generator):
        type_triples = list(sample_graph.triples((None, RDF.type, None)))
        assert len(type_triples) > 0

    def test_entities_have_labels(self, sample_graph, generator):
        label_triples = list(sample_graph.triples((None, RDFS.label, None)))
        assert len(label_triples) > 0

    def test_metadata_present(self, sample_graph, generator):
        metadata_uri = generator.clinpsy.ExtractionMetadata
        metadata_triples = list(sample_graph.triples((metadata_uri, None, None)))
        assert len(metadata_triples) > 0

    def test_metadata_has_token_count(self, sample_graph, generator):
        metadata_uri = generator.clinpsy.ExtractionMetadata
        token_triples = list(sample_graph.triples((metadata_uri, generator.clinpsy.totalTokens, None)))
        assert len(token_triples) == 1


class TestEntityClassification:

    def test_disorder_classification(self, generator):
        assert generator._classify_entity_simple("panic attack") == "Disorder"
        assert generator._classify_entity_simple("anxiety disorder") == "Disorder"

    def test_diagnostic_reference(self, generator):
        assert generator._classify_entity_simple("DSM-5") == "DiagnosticReference"
        assert generator._classify_entity_simple("diagnostic checklist") == "DiagnosticReference"

    def test_symptom_category(self, generator):
        assert generator._classify_entity_simple("cognitive symptoms") == "SymptomCategory"

    def test_default_clinical_entity(self, generator):
        assert generator._classify_entity_simple("serotonin") == "ClinicalEntity"

class TestURICreation:

    def test_basic_uri(self, generator):
        uri = generator._create_uri("panic attacks")
        assert isinstance(uri, URIRef)
        assert "panic_attacks" in str(uri)

    def test_special_chars_removed(self, generator):
        uri = generator._create_uri("DSM-5 (2013)")
        uri_str = str(uri)
        assert "(" not in uri_str
        assert ")" not in uri_str

    def test_whitespace_to_underscore(self, generator):
        uri = generator._create_uri("intense fear")
        assert "intense_fear" in str(uri)



class TestSerialization:

    def test_serialize_turtle(self, sample_graph, generator):
        output = generator.serialize(format="turtle")
        assert isinstance(output, str)
        assert len(output) > 0
        assert "clinpsy" in output


class TestStatistics:

    def test_statistics_keys(self, sample_graph, generator):
        stats = generator.get_statistics()
        assert 'total_triples' in stats
        assert 'unique_subjects' in stats
        assert 'unique_predicates' in stats
        assert 'type_counts' in stats

    def test_statistics_values_positive(self, sample_graph, generator):
        stats = generator.get_statistics()
        assert stats['total_triples'] > 0
        assert stats['unique_subjects'] > 0