import pytest
import networkx as nx
import plotly.graph_objects as go
from rdflib import Graph, Namespace, RDF, RDFS, Literal
from src.graph_visualizer.graph_visualizer import GraphVisualizer


@pytest.fixture
def visualizer():
    return GraphVisualizer()


@pytest.fixture
def sample_rdf_graph():
    """Create a small RDF graph for testing."""
    g = Graph()
    ns = Namespace("http://example.org/clinical-psychology#")
    g.bind("clinpsy", ns)

    g.add((ns.PanicAttack, RDF.type, ns.Disorder))
    g.add((ns.PanicAttack, RDFS.label, Literal("Panic Attack", lang="en")))
    g.add((ns.PanicAttack, ns.hasSymptom, ns.IntenseFear))
    g.add((ns.IntenseFear, RDF.type, ns.SymptomCategory))
    g.add((ns.IntenseFear, RDFS.label, Literal("Intense Fear", lang="en")))
    g.add((ns.DSM5, RDF.type, ns.DiagnosticReference))
    g.add((ns.PanicAttack, ns.refersToDiagnostic, ns.DSM5))

    return g

class TestGraphCreation:

    def test_creates_networkx_graph(self, visualizer, sample_rdf_graph):
        result = visualizer.create_graph_from_rdf(sample_rdf_graph)
        assert isinstance(result, nx.DiGraph)

    def test_graph_has_nodes(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        assert visualizer.G.number_of_nodes() > 0

    def test_graph_has_edges(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        assert visualizer.G.number_of_edges() > 0

    def test_metadata_triples_excluded(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        for node in visualizer.G.nodes():
            assert node != "ExtractionMetadata"

    def test_node_types_assigned(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        types = nx.get_node_attributes(visualizer.G, 'type')
        assert len(types) > 0

class TestCleanURI:

    def test_hash_fragment(self, visualizer):
        assert visualizer._clean_uri("http://example.org#PanicAttack") == "PanicAttack"

    def test_slash_path(self, visualizer):
        assert visualizer._clean_uri("http://example.org/PanicAttack") == "PanicAttack"

    def test_plain_string(self, visualizer):
        assert visualizer._clean_uri("PanicAttack") == "PanicAttack"

class TestPlotlyFigure:

    def test_returns_figure(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        fig = visualizer.create_plotly_figure(layout="spring")
        assert isinstance(fig, go.Figure)

    def test_empty_graph_returns_figure(self, visualizer):
        fig = visualizer.create_plotly_figure()
        assert isinstance(fig, go.Figure)

    def test_different_layouts(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        for layout in ["spring", "circular", "kamada_kawai"]:
            fig = visualizer.create_plotly_figure(layout=layout)
            assert isinstance(fig, go.Figure)


class TestGraphStatistics:

    def test_statistics_keys(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        stats = visualizer.get_graph_statistics()
        assert 'num_nodes' in stats
        assert 'num_edges' in stats
        assert 'node_types' in stats
        assert 'avg_degree' in stats

    def test_statistics_values(self, visualizer, sample_rdf_graph):
        visualizer.create_graph_from_rdf(sample_rdf_graph)
        stats = visualizer.get_graph_statistics()
        assert stats['num_nodes'] > 0
        assert stats['num_edges'] > 0