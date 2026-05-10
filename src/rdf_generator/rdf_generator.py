from rdflib import Graph, Namespace, Literal, URIRef, RDF, RDFS
from rdflib.namespace import XSD
from typing import Dict, List
import re
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RDFGenerator:
    """Generates RDF triples from NLP pipeline results"""

    def __init__(self, base_uri: str = "http://example.org/clinical-psychology#"):

        self.base_uri = base_uri 
        self.clinpsy = Namespace(base_uri)
        self.graph = Graph()

        #bind namespaces
        self.graph.bind("clinpsy", self.clinpsy)
        self.graph.bind("rdf", RDF)
        self.graph.bind("rdfs", RDFS)
        self.graph.bind("xsd", XSD)

        logger.info(f"RDF Generator initialized with base URI: {base_uri}")

    def generate_rdf(self, pipeline_results) -> Graph:
        """
        This method controls the generation of the RDF triples from the 
        results of the NLP pipeline.
        
        It returns a RDFLib graph with the generated triples
        """

        logger.info("Starting RDF generation")

        self.graph = Graph()
        self.graph.bind("clinpsy", self.clinpsy)
        self.graph.bind("rdf", RDF)
        self.graph.bind("rdfs", RDFS)
        self.graph.bind("xsd", XSD)

        logger.info("Mapping entities to RDF subjects")
        entity_count = self._map_entities(pipeline_results.entities, pipeline_results.doc)
        logger.info(f"Created {entity_count} entity-based triples")

        logger.info("Extracting definitions from dependency parsing!")
        def_count = self._extract_definitions(pipeline_results.doc)
        logger.info(f"Created {def_count} definition triples")

        logger.info("Extracting relationships from dependencies")
        rel_count = self._extract_relationships(pipeline_results.doc)
        logger.info(f"Created {rel_count} relationship triples")

        logger.info("Adding metadata")
        self._add_metadata(pipeline_results)

        total_triples = len(self.graph)
        logger.info(f"\n{'='*70}")
        logger.info(f"RDF GENERATION COMPLETE: {total_triples} total triples")
        logger.info(f"{'='*70}")
        
        return self.graph
    
    def _map_entities(self, entities: List[Dict], doc) -> int:
        """Maps detected entities to RDF subjects"""

        count = 0

        for entity in entities:
            text = entity['text']
            uri = self._create_uri(text)

            entity_type = self._classify_entity_simple(text)

            self.graph.add((uri, RDF.type, self.clinpsy[entity_type]))
            count += 1

            self.graph.add((uri, RDFS.label, Literal(text, lang="en")))
            count += 1
            
            logger.debug(f"Mapped: {text} → {entity_type}")
        
        return count
    
    def _classify_entity_simple(self, text: str) -> str: 
        """
            Method for entity classification using keyword matching.

            The keywords are matched by their order.
        """

        text_lower = text.lower()

        #diagnostic references checked first
        if any(word in text_lower for word in ['dsm', 'icd', 'checklist', 'association', 'diagnostic']):
            return "DiagnosticReference"
        
        #symptom patterns checked second
        if 'symptom' in text_lower:
            return 'SymptomCategory'

        #disorder patterns
        if any(word in text_lower for word in ['panic', 'attack', 'disorder', 'phobia', 'anxiety']):
            return "Disorder"
        
        #default -> generic entity
        return "ClinicalEntity"
    
    def _extract_definitions(self, doc) -> int:
        
        
        count = 0

        for sent in doc.sents:

            #first pattern -> noun copula (x are y)
            for token in sent:
                if token.dep_ == 'ROOT' and token.pos_ == 'NOUN':
                    has_copula = False 
                    subject = False 

                    for child in token.children:
                        if child.dep_ == 'cop' and child.lemma_ == 'be':
                            has_copula = True 
                        if child.dep_ == 'nsubj':
                            subject = self._get_noun_phrase(child)

                    if has_copula and subject:
                        definition = self._get_noun_phrase(token)

                        print(f"Pattern 1 (Noun Copula): {subject} are {definition}")
                        subject_uri = self._create_uri(subject)

                        self.graph.add((
                            subject_uri,
                            self.clinpsy.describedAs,
                            Literal(definition, lang="en")
                        ))
                        count += 1 
            
            #second pattern -> adjective copula (X are ADJ)
            for token in sent:
                if token.dep_ == 'ROOT' and token.pos_ == 'ADJ':
                    has_copula = False 
                    subject = None 

                    for child in token.children:
                        if child.dep_ == 'cop' and child.lemma_ == 'be':
                            has_copula = True 
                        if child.dep_ == 'nsubj':
                            subject = self._get_noun_phrase(child)

                    if has_copula and subject:
                        #get the adjective and its modifiers
                        definition = token.text 

                        #check for prepositional phrases
                        for child in token.children:
                            if child.dep_ == 'prep' and child.text.lower() in ['by', 'of']:
                                #retrieve the prepositional phrase
                                for grandchild in child.children:
                                    if grandchild.dep_ == 'pobj':
                                        prep_phrase = self._get_noun_phrase(grandchild)
                                        definition = f"{definition} {child.text} {prep_phrase}"

                        print(f"Pattern 2: (Adj. copula): {subject} are {definition}")
                        subject_uri = self._create_uri(subject)

                        self.graph.add((
                            subject_uri,
                            self.clinpsy.characterizedBy,
                            Literal(definition, lang="en")
                        ))
                        count += 1

            #third pattern -> passive definition (X is defined by Y)

            for token in sent:
                if token.lemma_ == 'define' and token.pos_ == 'VERB':
                    #check for passive auxiliary
                    has_passive = False 
                    subject = None 

                    for child in token.children:
                        if child.dep_ == 'auxpass' and child.lemma_ == 'be':
                            has_passive = True 
                        if child.dep_ == 'nsubjpass':
                            subject = self._get_noun_phrase(child)

                    if has_passive and subject:
                        #Look for nmod with "by" case marker to get what defines it 
                        definition = None 
                        for child in token.children:
                            #ScispaCy uses 'nmod' for passive "by" phrases
                            if child.dep_ == 'nmod':
                                #check if this nmod has "by" as a case marker
                                has_by = False 
                                for grandchild in child.children:
                                    if grandchild.dep_ == 'case' and grandchild.text.lower() == 'by':
                                        has_by = True 
                                        break 

                                if has_by:
                                    definition = self._get_noun_phrase(child)
                                    break 
                            
                        if definition:
                            print(f"Pattern 3 (Passive): {subject} is defined by {definition}")
                            subject_uri = self._create_uri(subject)

                            self.graph.add((
                                subject_uri,
                                self.clinpsy.definedBy,
                                Literal(definition, lang="en")
                            ))
                            count += 1
                        else:
                            print(f"Pattern 3: Found a passive but no 'by' phrase for: {subject}")

        print("---")
        print(f"Total definitions: {count}")
        print("---")

        return count 
        
    def _extract_relationships(self, doc) -> int: 
        """
            Extracts relationships from dependency parsing.
            Gets specific noun phrases, not entire sentences.
        """
        count = 0 

        print("---")
        print("Extracting relationships")
        print("---")

        for token in doc: 
            if token.lemma_ in ['accompany', 'list']:
                print(f"Found sign: '{token.text}' (lemma: {token.lemma_})")

                #extracting the subject from the root 
                root = token.head 
                while root.dep_ != 'ROOT':
                    root = root.head 

                subject = None 
                for child in root.children: 
                    if child.dep_ == 'nsubj':
                        subject = self._get_noun_phrase(child) 
                        break 
                
                print(f"Subject: '{subject}'")

                # Get object from nmod child 
                obj = None 
                for child in token.children:
                    if child.dep_ == 'nmod':
                        obj = self._get_noun_phrase(child)
                        #removing preposition prefix if present
                        obj = obj.replace('by ', '').replace('in the ', '').replace('in ', '')
                        print(f"  Object: '{obj}'")
                        break

                if subject and obj:
                    print(f"Creating relationship: {subject} -> {obj}")
                    subject_uri = self._create_uri(subject)
                    obj_uri = self._create_uri(obj)      

                    #determine the predicate
                    if 'symptom' in obj.lower():
                        predicate = self.clinpsy.hasSymptom
                        pred_name = "hasSymptom"
                    elif any(word in obj.lower() for word in ['dsm', 'icd', 'checklist']):
                        predicate = self.clinpsy.refersToDiagnostic
                        pred_name = "refersToDiagnostic"
                    else:
                        predicate = self.clinpsy.relatedTo
                        pred_name = "relatedTo"

                    self.graph.add((subject_uri, predicate, obj_uri))
                    count += 1 
                    print(f"Triple: {subject} --[{pred_name}] --> {obj}")
                else:
                    print(f"Missing subject={subject}, object={obj}")

        print("---")
        print(f"Total relationships: {count}")
        print("---")

        return count 


    def _get_noun_phrase(self, token) -> str:
        """   
            Get a clean noun phrase: just the noun and its direct modifiers.
            Does not include clauses, punctuation or propositional phrases.

            Args:
                token: Head token of the noun phrase

            Returns:
                Clean noun phrase string
        """

        # collect the tokens that are part of the noun phrase
        phrase_tokens = [token]

        # add direct modifiers
        for child in token.children:
            if child.dep_ in ['compound', 'amod', 'det', 'nummod']:
                phrase_tokens.append(child)
                # get compound of compounds
                for grandchild in child.children:
                    if grandchild.dep_ == 'compound':
                        phrase_tokens.append(grandchild)
                
            #for conjunctions (and/or), include the conjoined element
            elif child.dep_ in ['cc', 'conj']:
                phrase_tokens.append(child)

        #sort by position
        phrase_tokens.sort(key=lambda t: t.i)
        
        # join without punctuation
        return ' '.join([t.text for t in phrase_tokens if not t.is_punct])
    
    def _create_uri(self, text: str) -> URIRef:
        """  
        Create a valid URI from text.

        Args:
            text: Entity text 

        Returns:
            URIRef object 
        """

        # cleaning the text for URI
        clean = re.sub(r'[^\w\s-]', '', text)  # removes special chars
        clean = re.sub(r'\s+', '_', clean)      # replace spaces with underscore
        clean = clean.strip('_')  # removes trailing underscores

        return self.clinpsy[clean]
    
    def _add_metadata(self, pipeline_results) -> None: 
        """
        Add metadata about the extraction process.
        
        Args:
            pipeline_results: PipelineResults object
        """
        # create a metadata node
        metadata = self.clinpsy.ExtractionMetadata
        
        self.graph.add((metadata, RDF.type, self.clinpsy.Metadata))
        self.graph.add((metadata, self.clinpsy.extractionDate, 
                        Literal(datetime.now().isoformat(), datatype=XSD.dateTime)))
        self.graph.add((metadata, self.clinpsy.sourceText, 
                        Literal(pipeline_results.raw_text, lang="en")))
        self.graph.add((metadata, self.clinpsy.totalTokens, 
                        Literal(pipeline_results.num_tokens, datatype=XSD.integer)))
        self.graph.add((metadata, self.clinpsy.totalEntities, 
                        Literal(pipeline_results.num_entities, datatype=XSD.integer)))    

    def serialize(self, format: str = "turtle") -> str: 
        """  
        Serialize RDF graph to string.

        Args:
            format: RDF format (turtle, xml, n3, nt, etc.)
        
        Returns:
            Serialized RDF string 
        """
        logger.info(f"Serializing graph to {format} format")
        return self.graph.serialize(format=format)
    
    def save_to_file(self, filepath: str, format: str = "turtle") -> None:
        """
        Save RDF graph to file.
        
        Args:
            filepath: Path to output file
            format: RDF format
        """
        logger.info(f"Saving graph to {filepath}")
        self.graph.serialize(destination=filepath, format=format)
        logger.info(f"Graph saved successfully")
        

    def get_statistics(self) -> Dict: 
        """  
        Get statistics about the generated RDF graph.

        Returns:
            Dictionary of statistics
        """

        # counting triples by predicate
        predicates = {}
        for s, p, o in self.graph: 
            pred_name = str(p).split('#')[-1]
            predicates[pred_name] = predicates.get(pred_name, 0) + 1

        # counting subjects by type
        types = {}
        for s, p, o in self.graph.triples((None, RDF.type, None)):
            type_name = str(o).split('#')[-1]
            types[type_name] = types.get(type_name, 0) + 1
        
        return {
            'total_triples': len(self.graph),
            'unique_subjects': len(set(s for s, _, _ in self.graph)),
            'unique_predicates': len(set(p for _, p, _ in self.graph)),
            'predicate_counts': predicates,
            'type_counts': types
        }

    def print_graph(self) -> None:
        """Print the RDF graph"""
        print("RDF graph")
        print(self.serialize(format="turtle"))

    def print_statistics(self) -> None: 
        """Print statistics about the generated graph."""
        stats = self.get_statistics()
        
        print("RDF graph statistics")
        print(f"Total triples: {stats['total_triples']}")
        print(f"Unique subjects: {stats['unique_subjects']}")
        print(f"Unique predicates: {stats['unique_predicates']}")
        
        print("Triples by predicate:")
        for pred, count in sorted(stats['predicate_counts'].items()):
            print(f"  {pred}: {count}")
        
        print("Entities by type:")
        for type_name, count in sorted(stats['type_counts'].items()):
            print(f"  {type_name}: {count}")

































































