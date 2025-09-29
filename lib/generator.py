"""
Flashcard Generator - Core Logic
This module contains the main flashcard generation logic using spaCy NLP.
"""

import spacy
import re
from typing import List, Dict, Set, Tuple
from collections import defaultdict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FlashcardGenerator:
    """Main flashcard generator class using spaCy NLP processing."""
    
    def __init__(self):
        """Initialize the generator with spaCy model."""
        try:
            # Try to load the spaCy model
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("spaCy model loaded successfully")
        except OSError:
            # Fallback if model not available
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            raise ImportError("spaCy English model not available. Please install with: python -m spacy download en_core_web_sm")
        
        # Confidence scoring weights
        self.confidence_scores = {
            'definition': 0.9,
            'subject_verb_object': 0.8,
            'action': 0.7,
            'named_entity': 0.6,
            'fallback': 0.3
        }
    
    def preprocess_text(self, text: str) -> List[str]:
        """
        Preprocess the input text and split into sentences.
        
        Args:
            text: Raw input text
            
        Returns:
            List of cleaned sentences
        """
        if not text or not text.strip():
            return []
        
        # Basic text cleaning
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Process with spaCy for sentence segmentation
        doc = self.nlp(text)
        
        sentences = []
        for sent in doc.sents:
            sentence_text = sent.text.strip()
            
            # Filter sentences by length (5-60 tokens)
            if 5 <= len(sent) <= 60:
                sentences.append(sentence_text)
        
        return sentences
    
    def rule_definition(self, sentence: str, doc) -> Dict[str, str]:
        """
        Rule A: Definition pattern matching.
        Matches patterns like "X is Y" or "X are Y"
        
        Args:
            sentence: Input sentence
            doc: spaCy processed document
            
        Returns:
            Flashcard dict or None if no match
        """
        # Pattern matching for definitions
        definition_patterns = [
            r'(.+?)\s+(?:is|are)\s+(.+)',
            r'(.+?)\s+(?:means|refers to|represents)\s+(.+)',
            r'(.+?)\s+(?:defined as|known as)\s+(.+)'
        ]
        
        for pattern in definition_patterns:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                term = match.group(1).strip()
                definition = match.group(2).strip()
                
                # Validate the term is not too short/generic
                if len(term.split()) >= 1 and len(definition.split()) >= 2:
                    # Clean up the term
                    term = re.sub(r'^(the|a|an)\s+', '', term, flags=re.IGNORECASE).strip()
                    
                    question = f"What is {term}?"
                    answer = sentence
                    
                    return {
                        'q': question,
                        'a': answer,
                        'meta': {
                            'rule': 'definition',
                            'confidence': 'high',
                            'confidence_score': self.confidence_scores['definition'],
                            'length': len(sentence.split()),
                            'term': term,
                            'definition': definition
                        }
                    }
        
        return None
    
    def rule_subject_verb_object(self, sentence: str, doc) -> Dict[str, str]:
        """
        Rule B: Subject-Verb-Object pattern extraction.
        Uses spaCy dependency parsing to find SVO relationships.
        
        Args:
            sentence: Input sentence
            doc: spaCy processed document
            
        Returns:
            Flashcard dict or None if no match
        """
        # Find the root verb
        root_verb = None
        subject = None
        direct_object = None
        
        for token in doc:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                root_verb = token
                break
        
        if not root_verb:
            return None
        
        # Find subject
        for child in root_verb.children:
            if child.dep_ in ["nsubj", "nsubjpass"]:
                # Get the full noun phrase
                subject_tokens = [child]
                for grandchild in child.subtree:
                    if grandchild != child:
                        subject_tokens.append(grandchild)
                subject_tokens.sort(key=lambda x: x.i)
                subject = " ".join([t.text for t in subject_tokens])
                break
        
        # Find direct object
        for child in root_verb.children:
            if child.dep_ in ["dobj", "pobj"]:
                # Get the full noun phrase
                obj_tokens = [child]
                for grandchild in child.subtree:
                    if grandchild != child:
                        obj_tokens.append(grandchild)
                obj_tokens.sort(key=lambda x: x.i)
                direct_object = " ".join([t.text for t in obj_tokens])
                break
        
        if subject and root_verb and direct_object:
            # Create question using verb lemma
            verb_lemma = root_verb.lemma_
            
            # Handle different verb forms
            if verb_lemma in ["be", "is", "are", "was", "were"]:
                question = f"What is {subject}?"
            else:
                question = f"What does {subject} {verb_lemma}?"
            
            return {
                'q': question,
                'a': sentence,
                'meta': {
                    'rule': 'subject_verb_object',
                    'confidence': 'high',
                    'confidence_score': self.confidence_scores['subject_verb_object'],
                    'length': len(sentence.split()),
                    'subject': subject,
                    'verb': verb_lemma,
                    'object': direct_object
                }
            }
        
        return None
    
    def rule_action(self, sentence: str, doc) -> Dict[str, str]:
        """
        Rule C: Action/process pattern matching.
        Matches patterns like "X uses Y", "X includes Y", "X consists of Y"
        
        Args:
            sentence: Input sentence
            doc: spaCy processed document
            
        Returns:
            Flashcard dict or None if no match
        """
        action_patterns = [
            (r'(.+?)\s+(?:uses|utilizes|employs)\s+(.+)', "use"),
            (r'(.+?)\s+(?:includes|contains|comprises)\s+(.+)', "include"),
            (r'(.+?)\s+(?:consists of|is made of|is composed of)\s+(.+)', "consist of"),
            (r'(.+?)\s+(?:produces|generates|creates)\s+(.+)', "produce"),
            (r'(.+?)\s+(?:requires|needs|demands)\s+(.+)', "require")
        ]
        
        for pattern, action_type in action_patterns:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                subject = match.group(1).strip()
                object_part = match.group(2).strip()
                
                # Validate parts
                if len(subject.split()) >= 1 and len(object_part.split()) >= 1:
                    # Clean up subject
                    subject = re.sub(r'^(the|a|an)\s+', '', subject, flags=re.IGNORECASE).strip()
                    
                    question = f"What does {subject} {action_type}?"
                    
                    return {
                        'q': question,
                        'a': sentence,
                        'meta': {
                            'rule': 'action',
                            'confidence': 'medium',
                            'confidence_score': self.confidence_scores['action'],
                            'length': len(sentence.split()),
                            'subject': subject,
                            'action': action_type,
                            'object': object_part
                        }
                    }
        
        return None
    
    def rule_named_entity(self, sentence: str, doc) -> Dict[str, str]:
        """
        Rule D: Named entity with numbers/dates pattern.
        Extracts information involving dates, numbers, and named entities.
        
        Args:
            sentence: Input sentence
            doc: spaCy processed document
            
        Returns:
            Flashcard dict or None if no match
        """
        # Find named entities and numbers
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
        numbers = [ent.text for ent in doc.ents if ent.label_ in ["CARDINAL", "MONEY", "PERCENT"]]
        
        # Date-based questions
        if dates:
            date = dates[0]
            # Look for main subject/event in the sentence
            for ent in doc.ents:
                if ent.label_ in ["PERSON", "ORG", "EVENT", "PRODUCT"]:
                    question = f"When did {ent.text} occur?"
                    return {
                        'q': question,
                        'a': sentence,
                        'meta': {
                            'rule': 'named_entity',
                            'confidence': 'medium',
                            'confidence_score': self.confidence_scores['named_entity'],
                            'length': len(sentence.split()),
                            'entity': ent.text,
                            'date': date,
                            'entity_type': 'date'
                        }
                    }
            
            # Generic date question
            question = f"When did this event occur: {date}?"
            return {
                'q': question,
                'a': sentence,
                'meta': {
                    'rule': 'named_entity',
                    'confidence': 'medium',
                    'confidence_score': self.confidence_scores['named_entity'],
                    'length': len(sentence.split()),
                    'date': date,
                    'entity_type': 'date'
                }
            }
        
        # Number-based questions
        if numbers:
            number = numbers[0]
            # Look for what the number refers to
            question = f"What is the significance of {number}?"
            return {
                'q': question,
                'a': sentence,
                'meta': {
                    'rule': 'named_entity',
                    'confidence': 'medium',
                    'confidence_score': self.confidence_scores['named_entity'],
                    'length': len(sentence.split()),
                    'number': number,
                    'entity_type': 'number'
                }
            }
        
        return None
    
    def rule_fallback(self, sentence: str, doc) -> Dict[str, str]:
        """
        Rule E: Fallback rule for sentences that don't match other patterns.
        Creates generic questions for sentences of appropriate length.
        
        Args:
            sentence: Input sentence
            doc: spaCy processed document
            
        Returns:
            Flashcard dict or None if not suitable
        """
        sentence_length = len(sentence.split())
        
        # Only apply fallback to sentences of reasonable length
        if 6 <= sentence_length <= 40:
            # Try to extract the main subject
            main_subject = "this concept"
            
            # Look for the main noun phrase
            for chunk in doc.noun_chunks:
                if chunk.root.dep_ in ["nsubj", "ROOT"]:
                    main_subject = chunk.text
                    break
            
            # Clean up subject
            if main_subject != "this concept":
                main_subject = re.sub(r'^(the|a|an)\s+', '', main_subject, flags=re.IGNORECASE).strip()
                main_subject = main_subject[:50]  # Limit length
            
            question = f"What is the main idea about {main_subject}?"
            
            return {
                'q': question,
                'a': sentence,
                'meta': {
                    'rule': 'fallback',
                    'confidence': 'low',
                    'confidence_score': self.confidence_scores['fallback'],
                    'length': sentence_length,
                    'subject': main_subject
                }
            }
        
        return None
    
    def generate_flashcards(self, text: str) -> List[Dict[str, str]]:
        """
        Main method to generate flashcards from input text.
        
        Args:
            text: Input study material
            
        Returns:
            List of flashcard dictionaries
        """
        if not text or not text.strip():
            return []
        
        # Preprocess text into sentences
        sentences = self.preprocess_text(text)
        
        if not sentences:
            return []
        
        flashcards = []
        seen_questions = set()  # For deduplication
        
        # Process each sentence through the rules
        for sentence in sentences:
            try:
                # Process sentence with spaCy
                doc = self.nlp(sentence)
                
                # Apply rules in priority order
                rules = [
                    self.rule_definition,
                    self.rule_subject_verb_object,
                    self.rule_action,
                    self.rule_named_entity,
                    self.rule_fallback
                ]
                
                card = None
                for rule in rules:
                    card = rule(sentence, doc)
                    if card:
                        break
                
                # Add card if generated and not duplicate
                if card:
                    question_normalized = card['q'].lower().strip()
                    if question_normalized not in seen_questions:
                        seen_questions.add(question_normalized)
                        flashcards.append(card)
                        
            except Exception as e:
                logger.warning(f"Error processing sentence: {sentence[:50]}... Error: {str(e)}")
                continue
        
        # Sort by confidence score
        flashcards.sort(key=lambda x: x['meta']['confidence_score'], reverse=True)
        
        logger.info(f"Generated {len(flashcards)} flashcards from {len(sentences)} sentences")
        return flashcards


# Convenience function for direct use
def generate_flashcards(text: str) -> List[Dict[str, str]]:
    """
    Convenience function to generate flashcards from text.
    
    Args:
        text: Input study material
        
    Returns:
        List of flashcard dictionaries
    """
    generator = FlashcardGenerator()
    return generator.generate_flashcards(text)


# Example usage and testing
if __name__ == "__main__":
    # Test the generator
    test_text = """
    Photosynthesis is the process by which plants convert sunlight into energy.
    The heart pumps blood throughout the body.
    A compiler translates source code into machine code.
    In 2020, company X launched product Y.
    Machine learning algorithms use statistical methods to improve performance.
    """
    
    generator = FlashcardGenerator()
    cards = generator.generate_flashcards(test_text)
    
    print(f"Generated {len(cards)} flashcards:")
    for i, card in enumerate(cards, 1):
        print(f"\n{i}. Question: {card['q']}")
        print(f"   Answer: {card['a']}")
        print(f"   Rule: {card['meta']['rule']}")
        print(f"   Confidence: {card['meta']['confidence']}")
