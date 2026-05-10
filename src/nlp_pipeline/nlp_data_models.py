import spacy
from spacy.tokens import Doc
from dataclasses import dataclass, asdict
from typing import Dict, List 

@dataclass 
class InputText:
    """Input text with validation"""
    content: str 
    max_length: int = 2000

    def strip(self) -> str: 
        return self.content.strip()
    
    def validate(self) -> bool:
        return len(self.content.strip()) <= self.max_length and len(self.content.strip()) > 0

@dataclass 
class Token:
    """Represents a single token with its features of language"""
    text: str 
    lemma: str 
    pos: str 
    tag: str 
    dep: str 
    is_stop: bool 
    is_alpha: bool 
    is_punct: bool 

@dataclass 
class Entity:
    """Represents a named entity"""
    text: str 
    label: str 
    start_char: int 
    end_char: int 

@dataclass 
class Dependency:
    """Represents a dependency relation"""
    token: str 
    pos: str 
    dep: str 
    head: str 
    head_pos: str 
    children: List[str]

@dataclass 
class PipelineResults:
    """Contains all results from pipeline execution"""
    raw_text: str 
    normalized_text: str 
    tokens: List[Dict]
    num_tokens: int 
    pos_tags: List[Dict]
    entities: List[Dict]
    num_entities: int 
    dependencies: List[Dict]
    sentences: List[str]
    lemmas: List[Dict]
    filtered_tokens: List[Dict]
    num_stopwords_removed: int 

    doc: Doc = None #the original spaCy Doc for further processing

    def to_dict(self) -> Dict:
        """Convert to a dictionary, excluding the doc object"""
        result = asdict(self)
        result.pop('doc', None)
        return result 
