import networkx as nx
import plotly.graph_objects as go
from rdflib import Graph, Namespace, RDF, RDFS
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GraphVisualizer:

    def __init__(self):
        self.G = nx.DiGraph()
        self.node_colors = {
            'Disorder': '#FF6B6B',           
            'SymptomCategory': '#4ECDC4',    
            'DiagnosticReference': '#45B7D1', 
            'ClinicalEntity': '#95E1D3',     
            'Metadata': '#FFA07A'           
        }

    def create_graph_from_rdf(self, rdf_graph: Graph) -> nx.DiGraph:

        logger.info(f"Converting RDF graph to NetworkX graph")

        self.G = nx.DiGraph()

        node_types = {}
        node_labels = {}

        for s, p, o in rdf_graph:
            subject = self._clean_uri(str(s))
            predicate = self._clean_uri(str(p))

            # checking for type declaration
            if str(p).endswith('type'):
                node_types[subject] = self._clean_uri(str(o))
            
            # check for label
            if str(p).endswith('label'):
                node_labels[subject] = str(o)

        # second loop for edges
        for s, p, o in rdf_graph:
            subject = self._clean_uri(str(s))
            predicate = self._clean_uri(str(p))

            # skipping metadata triples (type, label, metadata properties)
            if predicate in ['type', 'label', 'extractionDate', 'sourceText', 
                           'totalTokens', 'totalEntities']:
                continue

            # skipping metadata nodes
            if subject == 'ExtractionMetadata':
                continue 

            # handling objects (might be URI or literal)
            if str(o).startswith('http://'):
                obj = self._clean_uri(str(o))
            else:
                # It's a literal - create a special node for it
                obj = f'"{str(o)[:30]}..."' if len(str(o)) > 30 else f'"{str(o)}"'
                node_types[obj] = 'Literal'

            # add edge 
            self.G.add_edge(subject, obj, label=predicate)

            # store node types
            if subject not in node_types:
                node_types[subject] = 'Unknown'
            if obj not in node_types:
                node_types[obj] = 'Unknown'

        # add node attributes
        nx.set_node_attributes(self.G, node_types, 'type')
        nx.set_node_attributes(self.G, node_labels, 'display_label')
        
        logger.info(f"Created graph with {self.G.number_of_nodes()} nodes and {self.G.number_of_edges()} edges")
        
        return self.G
    
    def _clean_uri(self, uri: str) -> str:

        if '#' in uri:
            return uri.split('#')[-1]
        elif '/' in uri:
            return uri.split('/')[-1]
        return uri
    
    def create_plotly_figure(self, layout: str = 'spring') -> go.Figure:
        """   
        Creating a Plotly figure.

        Args:
            layout: Graph layout algorithm ('spring', 'circular', 'kamada_kawai')
            
        Returns:
            Plotly Figure object
        """

        if self.G.number_of_nodes() == 0:
            logger.warning("Graph is empty, cannot create visualization")
            return go.Figure()
        
        if layout == 'spring':
            pos = nx.spring_layout(self.G, k=2, iterations=50)
        elif layout == 'circular':
            pos = nx.circular_layout(self.G)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(self.G)
        else:
            pos = nx.spring_layout(self.G)

        edge_traces = []
        for edge in self.G.edges(data=True):
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            
            # Edge line
            edge_trace = go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=2, color='#888'),
                hoverinfo='none',
                showlegend=False
            )
            edge_traces.append(edge_trace)
            
            # Edge label (predicate)
            label = edge[2].get('label', '')
            edge_label = go.Scatter(
                x=[(x0 + x1) / 2],
                y=[(y0 + y1) / 2],
                mode='text',
                text=[label],
                textfont=dict(size=10, color='#555'),
                hoverinfo='none',
                showlegend=False
            )
            edge_traces.append(edge_label)
        
        # Create node trace
        node_x = []
        node_y = []
        node_colors = []
        node_text = []
        node_hover = []
        
        for node in self.G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            node_type = self.G.nodes[node].get('type', 'Unknown')
            color = self.node_colors.get(node_type, '#CCCCCC')
            node_colors.append(color)
            
            display_label = self.G.nodes[node].get('display_label', node)
            node_text.append(display_label)
            
            hover_text = f"<b>{display_label}</b><br>Type: {node_type}<br>URI: {node}"
            node_hover.append(hover_text)
        
        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            marker=dict(
                size=30,
                color=node_colors,
                line=dict(width=2, color='white')
            ),
            text=node_text,
            textposition='top center',
            textfont=dict(size=10),
            hovertext=node_hover,
            hoverinfo='text',
            showlegend=False
        )

        fig = go.Figure(data=edge_traces + [node_trace])

        fig.update_layout(
            title={
                'text': 'Clinical Psychology Knowledge Graph',
                'x': 0.5,
                'xanchor': 'center'
            },
            showlegend=False,
            hovermode='closest',
            margin=dict(b=0, l=0, r=0, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            height=600
        )

        legend_items = []
        for node_type, color in self.node_colors.items():
            # Check if this type exists in the graph
            if any(self.G.nodes[n].get('type') == node_type for n in self.G.nodes()):
                legend_items.append(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode='markers',
                        marker=dict(size=10, color=color),
                        name=node_type,
                        showlegend=True
                    )
                )
        
        if legend_items:
            fig.add_traces(legend_items)
            fig.update_layout(showlegend=True, legend=dict(x=1, y=1))
        
        return fig
    
    def get_graph_statistics(self) -> Dict: 
        if self.G.number_of_nodes == 0:
            return {}
        
        type_counts = {}
        for node in self.G.nodes():
            node_type = self.G.nodes[node].get('type', 'Unknown')
            type_counts[node_type] = type_counts.get(node_type, 0) + 1

        degree_centrality = nx.degree_centrality(self.G)
        top_nodes = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:5]
        
        return {
            'num_nodes': self.G.number_of_nodes(),
            'num_edges': self.G.number_of_edges(),
            'node_types': type_counts,
            'avg_degree': sum(dict(self.G.degree()).values()) / self.G.number_of_nodes(),
            'top_central_nodes': [(node, round(cent, 3)) for node, cent in top_nodes],
            'is_connected': nx.is_weakly_connected(self.G)
        }
