import spacy
from spacy.tokens import Doc
from typing import Dict, List
import logging
import re

from .nlp_data_models import Token, Entity, Dependency, PipelineResults, InputText

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PipelineExecutor:
    """
    Executes the NLP pipeline steps sequentially and documents results.
    Uses ScispaCy without custom modification to evaluate framework capabilities
    """

    def __init__(self, model_name: str = "en_core_sci_md"):
      
        self.model_name = model_name 
        self.nlp = None
        self._load_model()

    def _load_model(self) -> None:
     
        try:
            logger.info(f"Loading model: {self.model_name}")
            self.nlp = spacy.load(self.model_name)
            logger.info(f"Model loaded. Pipeline: {self.nlp.pipe_names}")
        except OSError as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def execute_pipeline(self, text: str) -> PipelineResults:

        logger.info("Starting NLP pipeline")
        
        if isinstance(text, InputText):
            if not text.validate():
                raise ValueError(f"Input text is invalid (empty or exceeds {text.max_length} characters)")
            raw_text = text.strip()
        else:
            raw_text = text 

        logger.info("Step 1: Normalization")
        normalized_text = self._normalize(text)
        logger.info(f"Original length: {len(raw_text)} chars")
        logger.info(f"Normalized length: {len(normalized_text)} chars")

        logger.info("Processing with ScispaCy")
        doc = self.nlp(normalized_text)

        logger.info("Step 2: Tokenization")
        tokens = self._tokenize(doc)
        logger.info(f"Number of tokens: {len(tokens)}")

        logger.info("Step 3: POS tagging")
        pos_tags = self._pos_tags(doc)
        logger.info(f"POS tags assigned: {len(pos_tags)}")

        logger.info("Step 4: Named Entity Recognition")
        entities = self._extract_entities(doc)
        logger.info(f"Entities found: {len(entities)}")
        if entities:
            for ent in entities:
                logger.info(f"  - '{ent['text']}' → {ent['label']}")
        else:
            logger.info("  No entities detected by ScispaCy")

        logger.info("Step 5: Dependency Parsing")
        dependencies = self._parse_dependencies(doc)
        sentences = self._extract_sentences(doc)
        logger.info(f"Dependencies parsed: {len(dependencies)}")
        logger.info(f"Sentences detected: {len(sentences)}")

        logger.info("Step 6: Lemmatization")
        lemmas = self._lemmatize(doc)
        logger.info(f"Lemmas generated: {len(lemmas)}")

        logger.info("Step 7: Stopword removal")
        filtered_tokens = self._remove_stopwords(doc)
        num_stopwords = len(tokens) - len(filtered_tokens)
        logger.info(f"Stopwords removed: {num_stopwords}")
        logger.info(f"Remaining tokens: {len(filtered_tokens)}")

        logger.info("Pipeline complete")

        return PipelineResults(
            raw_text=raw_text,
            normalized_text=normalized_text,
            tokens=tokens,
            num_tokens=len(tokens),
            pos_tags=pos_tags,
            entities=entities,
            num_entities=len(entities),
            dependencies=dependencies,
            sentences=sentences,
            lemmas=lemmas,
            filtered_tokens=filtered_tokens,
            num_stopwords_removed=num_stopwords,
            doc=doc
        )
    
    # Utility functions for NLP

    def _normalize(self, text: str) -> str:
        """Basic normalization of the text"""

        #removal of extra whitespace
        normalized = re.sub(r'\s+', ' ', text)
        normalized = normalized.strip()

        #no lowercasing -> scispaCy expects original casing
        #no punctuation removal for sentence boundaries
        return normalized 
    
    def _tokenize(self, doc: Doc) -> List[Dict]:
        """Returns the tokens extracted by ScispaCy in a structured manner"""

        tokens = []
        for token in doc:
            tokens.append({
                'text': token.text,
                'index': token.i,
                'is_alpha': token.is_alpha,
                'is_punct': token.is_punct,
                'is_space': token.is_space,
                'is_digit': token.is_digit
            })
        return tokens
    
    def _pos_tags(self, doc: Doc) -> List[Dict]:
        """Returns the POS tags extracted by ScispaCy in a structured manner."""

        pos_tags = []
        for token in doc:
            pos_tags.append({
                'text': token.text,
                'pos': token.pos_,           
                'tag': token.tag_,           
                'description': spacy.explain(token.pos_)
            })
        return pos_tags
    
    def _extract_entities(self, doc: Doc) -> List[Dict]:
        """Returns the named entities extracted by scispaCy in a structured manner"""

        entities = []
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char,
                'start_token': ent.start,
                'end_token': ent.end 
            })

        return entities 
        
    def _parse_dependencies(self, doc) -> List[Dict]:
        """Extracts and returns dependencies parsed by ScispaCy"""

        dependencies = []
        for token in doc:
            dependencies.append({
                'token': token.text,
                'pos': token.pos_,
                'dep': token.dep_,
                'dep_description': spacy.explain(token.dep_),
                'head': token.head.text,
                'head_pos': token.head.pos_,
                'children': [child.text for child in token.children]
            })
        
        return dependencies 
    
    def _extract_sentences(self, doc: Doc) -> List[str]:
        """Extracts the sentence boundaries from the ScispaCy processed doc"""

        return [sent.text.strip() for sent in doc.sents]

    def _lemmatize(self, doc: Doc) -> List[Dict]:
        """Extracts the base words (lemmas) from ScispaCys processed document"""
        
        lemmas = []
        for token in doc:
            lemmas.append({
                'text': token.text,
                'lemma': token.lemma_,
                'changed': token.text.lower() != token.lemma_
            })

        return lemmas 
    
    
    def _remove_stopwords(self, doc: Doc) -> List[Dict]:
        """Removes stopwords using ScispaCy's built in stopword list"""

        filtered = []
        for token in doc:
            if not token.is_stop and not token.is_punct and not token.is_space:
                filtered.append({
                    'text': token.text,
                    'lemma': token.lemma_,
                    'pos': token.pos_
                })

        return filtered
    
    def get_statistics(self, results: PipelineResults) -> Dict:
        """Returns statistics about the pipeline's execution"""

        return {
            'total_tokens': results.num_tokens,
            'total_entities': results.num_entities,
            'total_sentences': len(results.sentences),
            'stopwords_removed': results.num_stopwords_removed,
            'tokens_after_filtering': len(results.filtered_tokens),
            'stopword_percentage': round(
                (results.num_stopwords_removed / results.num_tokens * 100), 2
            ) if results.num_tokens > 0 else 0,
            'entity_density': round(
                (results.num_entities / results.num_tokens * 100), 2
            ) if results.num_tokens > 0 else 0
        }
    
    def print_step_results(self, results: PipelineResults) -> None: 
        """Prints out the results of each step of the pipelne"""

        print("Pipeline results")

        print("Normalization results")
        print(f"Original: {results.raw_text[:100]}...")
        print(f"Normalized: {results.normalized_text[:100]}...")

        print("Tokenization results")
        print(f"Total tokens: {results.num_tokens}")
        print(f"Sample tokens: {[t['text'] for t in results.tokens[:10]]}")
        
        print("POS tagging results")
        print("Sample POS tags (ten)")
        for pos in results.pos_tags[:10]:
            print(f"  {pos['text']:20} -> {pos['pos']:10} ({pos['tag']})")
        
        print("Named Entity Recognition results")
        if results.entities:
            print(f"Found {results.num_entities} entities:")
            for ent in results.entities:
                print(f" {ent['text']:30} -> {ent['label']}")
        else:
            print("  No entities detected")

        print("Dependency parsing results")
        print(f"Detected {len(results.sentences)} sentence(s)")
        print("Sample dependencies (five):")
        for dep in results.dependencies[:5]:
            print(f"  {dep['token']} --[{dep['dep']}]--> {dep['head']}")

        print("Lemmatization results")
        changed = [l for l in results.lemmas if l['changed']][:10]
        print(f"Number of changed tokens: {len(changed)}")
        print("Ten tokens that changed:")
        for lemma in changed: 
            print(f"  {lemma['text']:20} -> {lemma['lemma']}")
        
        print("Stopword removal results")
        print(f"Removed {results.num_stopwords_removed} stopwords")
        print(f"Remaining: {len(results.filtered_tokens)} tokens")
        print(f"Sample filtered: {[t['text'] for t in results.filtered_tokens[:10]]}")

        print("Pipeline statistics")
        stats = self.get_statistics(results)
        for key, value in stats.items():
            print(f" {key} : {value}")

    