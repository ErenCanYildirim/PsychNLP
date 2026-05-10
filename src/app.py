import streamlit as st
import pandas as pd
from datetime import datetime

from nlp_pipeline.nlp_data_models import InputText
from nlp_pipeline.nlp_processor import PipelineExecutor
from rdf_generator.rdf_generator import RDFGenerator
from graph_visualizer.graph_visualizer import GraphVisualizer

st.set_page_config(
    page_title = "PsychNLP - Clinical text analysis",
    page_icon = "",
    layout="wide"
)

if 'executor' not in st.session_state:
    st.session_state.executor = PipelineExecutor()
if 'generator' not in st.session_state:
    st.session_state.generator = RDFGenerator()

st.title("PsychNLP - Text analysis system for clinical psychology")
st.markdown("Automated NLP pipeline for extracting structured knowledge from clinical text")

with st.sidebar:
    st.header("About")
    st.markdown("""
        This system processes clinical psychology text using:
        
        **Pipeline Steps:**
        1. Normalization
        2. Tokenization
        3. POS Tagging
        4. Named Entity Recognition
        5. Dependency Parsing
        6. Lemmatization
        7. Stopword Removal
    """)

    st.header("Example Text")
    if st.button("Load Example"):
        st.session_state.sample_text = """Panic attacks are discrete episodes of intense fear or discomfort, accompanied by physical and cognitive symptoms, as listed in the DSM-5 panic attack checklist (American Psychiatric Association, 2013)."""

st.header("Input text")

if 'sample_text' in st.session_state:
    default_text = st.session_state.sample_text
else:
    default_text = ""

input_text = st.text_area(
    "Paste clinical text here:",
    value=default_text,
    height=150,
    placeholder="Enter or paste clinical psychology text for analysis..."
)

st.caption(f"Characters: {len(input_text)}/2000")

# buttons for analysis
col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    analyze_button = st.button("Analyze Text", type="primary", use_container_width=True)
with col2:
    clear_button = st.button("Clear", use_container_width=True)

if clear_button:
    st.session_state.clear()
    st.rerun()

if analyze_button:
    if not input_text.strip():
        st.error("Please enter some text to analyze")
    else:
        text_input = InputText(content=input_text)

        if not text_input.validate():
            st.error(f"Text exceeds maximum length of {text_input.max_length} characters. Current length: {len(input_text.strip())}")

        else:
            with st.spinner("Processing text through NLP pipeline..."):
                try:
                    results = st.session_state.executor.execute_pipeline(input_text)
                    st.session_state.results = results

                    graph = st.session_state.generator.generate_rdf(results)
                    st.session_state.graph = graph
                    
                    st.success("Analysis complete!")
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")

if 'results' in st.session_state:
    results = st.session_state.results

    st.markdown("---")
    st.header("Analysis results")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Tokens", results.num_tokens)
    with col2:
        st.metric("Entities", results.num_entities)
    with col3:
        st.metric("Sentences", len(results.sentences))
    with col4:
        st.metric("Stopwords removed", results.num_stopwords_removed)

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Entities",
        "Tokens & POS",
        "Dependencies",
        "Lemmas",
        "RDF Triples",
        "Knowledge Graph",
        "Export"
    ])

    with tab1:
        st.subheader("Named Entities detected by ScispaCy")

        if results.entities:

            entities_df = pd.DataFrame(results.entities)
            entities_df = entities_df[['text', 'label', 'start_char', 'end_char']]
            entities_df.columns = ['Entity Text', 'Label', 'Start', 'End']
            
            st.dataframe(entities_df, use_container_width=True, hide_index=True)
            
            st.subheader("Entity Distribution")
            entity_counts = entities_df['Label'].value_counts()
            st.bar_chart(entity_counts)
        else:
            st.info("No entities detected by ScispaCy")

    with tab2:
        st.subheader("Tokenization & Part-of-Speech Tagging")
        
        tokens_display = results.pos_tags[:20]
        tokens_df = pd.DataFrame(tokens_display)
        tokens_df = tokens_df[['text', 'pos', 'tag', 'description']]
        tokens_df.columns = ['Token', 'POS', 'Tag', 'Description']
        
        st.dataframe(tokens_df, use_container_width=True, hide_index=True)
        
        if len(results.pos_tags) > 20:
            st.info(f"Showing first 20 of {len(results.pos_tags)} tokens")
        
        st.subheader("POS Tag Distribution")
        pos_counts = pd.DataFrame(results.pos_tags)['pos'].value_counts()
        st.bar_chart(pos_counts)


    with tab3: 
        st.subheader("Dependency Parsing")

        st.markdown("**Detected sentences**")
        for i, sent in enumerate(results.sentences, 1):
            st.markdown(f"{i}. {sent}")

        st.markdown("**Dependency Relations:**")

        deps_display = results.dependencies[:15]
        deps_df = pd.DataFrame(deps_display)
        deps_df = deps_df[['token', 'pos', 'dep', 'head']]
        deps_df.columns = ['Token', 'POS', 'Dependency', 'Head']
        
        st.dataframe(deps_df, use_container_width=True, hide_index=True)
        
        if len(results.dependencies) > 15:
            st.info(f"Showing first 15 of {len(results.dependencies)} dependencies")
    
    with tab4:
        st.subheader("Lemmatization Results")
        
        # only displaying lemmas that changed
        changed_lemmas = [l for l in results.lemmas if l['changed']]
        
        if changed_lemmas:
            lemmas_df = pd.DataFrame(changed_lemmas)
            lemmas_df = lemmas_df[['text', 'lemma']]
            lemmas_df.columns = ['Original', 'Lemma']
            
            st.dataframe(lemmas_df, use_container_width=True, hide_index=True)
            st.info(f"{len(changed_lemmas)} tokens were lemmatized (changed from original form)")
        else:
            st.info("No tokens were lemmatized (all remain in original form)")
    
    with tab5:
        st.subheader("Generated RDF knowledge graph")
        
        if 'graph' in st.session_state:
            graph = st.session_state.graph
            stats = st.session_state.generator.get_statistics()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Triples", stats['total_triples'])
            with col2:
                st.metric("Unique Subjects", stats['unique_subjects'])
            with col3:
                st.metric("Unique Predicates", stats['unique_predicates'])
            
            st.subheader("Entities by Type")
            if stats['type_counts']:
                types_df = pd.DataFrame(
                    list(stats['type_counts'].items()),
                    columns=['Type', 'Count']
                )
                st.dataframe(types_df, use_container_width=True, hide_index=True)
            
            st.subheader("RDF Triples (Turtle Format)")
            turtle_output = st.session_state.generator.serialize(format="turtle")
            st.code(turtle_output, language="turtle", line_numbers=True)
            
        else:
            st.info("RDF graph not yet generated")

    with tab6:
        st.subheader("Knowledge graph visualizer")

        if 'graph' in st.session_state:
            graph = st.session_state.graph 

            if 'visualizer' not in st.session_state:
                st.session_state.visualizer = GraphVisualizer()

            visualizer = st.session_state.visualizer 

            col1, col2 = st.columns([1,3])
            with col1:
                layout_option = st.selectbox(
                    "Graph Layout:",
                    ["spring", "circular", "kamada_kawai"],
                    index=0,
                    help="Choose how nodes are positioned"
                )

            if st.button("Generate Visualization", type="primary"):
                with st.spinner("Creating knowledge graph..."):
                    
                    visualizer.create_graph_from_rdf(graph)
                    stats = visualizer.get_graph_statistics()

                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Nodes", stats.get('num_nodes', 0))
                    with col2:
                        st.metric("Edges", stats.get('num_edges', 0))
                    with col3:
                        st.metric("Avg Connections", 
                                round(stats.get('avg_degree', 0), 2))
                    with col4:
                        connected = stats.get('is_connected', False)
                        st.metric("Connected", "Yes" if connected else "No")

                    fig = visualizer.create_plotly_figure(layout=layout_option)
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Node Distribution")
                    if 'node_types' in stats:
                        types_df = pd.DataFrame(
                            list(stats['node_types'].items()),
                            columns=['Type', 'Count']
                        )
                        st.dataframe(types_df, use_container_width=True, hide_index=True)
                    
                    if 'top_central_nodes' in stats and stats['top_central_nodes']:
                        st.subheader("Most Connected Entities")
                        st.markdown("*Entities with the most relationships:*")
                        for i, (node, centrality) in enumerate(stats['top_central_nodes'], 1):
                            st.markdown(f"{i}. **{node}** (centrality: {centrality})")
            
            else:
                st.info("Click 'Generate Visualization' to generate a visual knowledge graph!")
                st.markdown("""
                            **Legend**
                            - 🔴 **Red nodes**: Disorders
                            - 🔵 **Blue nodes**: Diagnostic references  
                            - 🟢 **Green nodes**: Symptom categories
                            - ⚪ **Light nodes**: Clinical entities
                            - **Edges**: Relationships between entities (labeled with predicates)

                            **Interaction:**
                            - Hover over nodes to see details
                            - Zoom and pan to explore
                            - Different layouts show different perspectives
                            """)
        else: 
            st.info("Generate RDF triples first to visualize the knowledge graph")

    with tab7:
        st.subheader("Export results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Download RDF triples")
            if 'graph' in st.session_state:
                turtle_output = st.session_state.generator.serialize(format="turtle")

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"clinical_rdf_{timestamp}.ttl"
                
                st.download_button(
                    label="Download as Turtle (.ttl)",
                    data=turtle_output,
                    file_name=filename,
                    mime="text/turtle",
                    use_container_width=True 
                )
            else: 
                st.info("Generate RDF triples first")
        
        with col2: 
            st.markdown("#### Download pipeline results ####")

            if 'results' in st.session_state:
                import json 

                summary = {
                    'text': results.raw_text,
                    'statistics': {
                        'tokens': results.num_tokens,
                        'entities': results.num_entities,
                        'sentences': len(results.sentences),
                        'stopwords_removed': results.num_stopwords_removed
                    },
                    'entities': results.entities,
                    'sentences': results.sentences
                }
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"nlp_results_{timestamp}.json"
                
                st.download_button(
                    label="Download as JSON",
                    data=json.dumps(summary, indent=2),
                    file_name=filename,
                    mime="application/json",
                    use_container_width=True
                )

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <small>Clinical Psychology Text Analysis System | NLP Internship Project | ScispaCy + RDFLib</small>
</div>
""", unsafe_allow_html=True)