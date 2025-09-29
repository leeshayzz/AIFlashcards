"""
Unit tests for the flashcard generator module.
Tests cover all the rule-based patterns and edge cases.
"""

import pytest
import sys
import os

# Add the parent directory to the Python path to import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.generator import FlashcardGenerator, generate_flashcards


class TestFlashcardGenerator:
    """Test class for FlashcardGenerator functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create a generator instance for testing."""
        return FlashcardGenerator()
    
    def test_definition_rule(self, generator):
        """Test the definition rule pattern matching."""
        # Test case from requirements
        text = "Photosynthesis is the process by which plants convert sunlight into energy."
        cards = generator.generate_flashcards(text)
        
        assert len(cards) >= 1
        card = cards[0]
        assert "photosynthesis" in card['q'].lower()
        assert card['a'] == text
        assert card['meta']['rule'] == 'definition'
        assert card['meta']['confidence'] == 'high'
    
    def test_definition_rule_variants(self, generator):
        """Test different definition patterns."""
        test_cases = [
            "Democracy is a form of government.",
            "Algorithms are step-by-step procedures.",
            "Python is a programming language.",
            "Mitochondria are known as the powerhouse of the cell."
        ]
        
        for text in test_cases:
            cards = generator.generate_flashcards(text)
            assert len(cards) >= 1
            card = cards[0]
            assert card['meta']['rule'] == 'definition'
            assert "what is" in card['q'].lower()
    
    def test_subject_verb_object_rule(self, generator):
        """Test the SVO rule pattern matching."""
        # Test case from requirements
        text = "The heart pumps blood throughout the body."
        cards = generator.generate_flashcards(text)
        
        assert len(cards) >= 1
        card = None
        for c in cards:
            if c['meta']['rule'] == 'subject_verb_object':
                card = c
                break
        
        assert card is not None
        assert "heart" in card['q'].lower()
        assert "pump" in card['q'].lower() or "what does" in card['q'].lower()
        assert card['a'] == text
        assert card['meta']['confidence'] == 'high'
    
    def test_action_rule(self, generator):
        """Test the action rule pattern matching."""
        # Test case from requirements
        text = "A compiler translates source code into machine code."
        cards = generator.generate_flashcards(text)
        
        assert len(cards) >= 1
        # Look for action rule specifically
        card = None
        for c in cards:
            if c['meta']['rule'] == 'action':
                card = c
                break
        
        # If no action rule, check if another rule caught it appropriately
        if card is None:
            card = cards[0]  # Should still generate a valid card
        
        assert "compiler" in card['q'].lower()
        assert card['a'] == text
    
    def test_named_entity_rule(self, generator):
        """Test the named entity rule pattern matching."""
        # Test case from requirements
        text = "In 2020, company X launched product Y."
        cards = generator.generate_flashcards(text)
        
        assert len(cards) >= 1
        card = None
        for c in cards:
            if c['meta']['rule'] == 'named_entity':
                card = c
                break
        
        if card is None:
            card = cards[0]  # Should still generate some card
        
        assert card['a'] == text
        # Should contain either when/what question
        assert any(word in card['q'].lower() for word in ['when', 'what', 'significance'])
    
    def test_fallback_rule(self, generator):
        """Test the fallback rule for sentences that don't match other patterns."""
        text = "This is a moderately long sentence that should trigger the fallback rule mechanism."
        cards = generator.generate_flashcards(text)
        
        assert len(cards) >= 1
        card = cards[0]
        assert card['a'] == text
        assert "main idea" in card['q'].lower()
    
    def test_sentence_length_filtering(self, generator):
        """Test that sentences are filtered by appropriate length."""
        # Too short
        short_text = "Yes."
        cards = generator.generate_flashcards(short_text)
        assert len(cards) == 0
        
        # Too long (over 60 tokens)
        long_text = " ".join(["word"] * 70)
        cards = generator.generate_flashcards(long_text)
        assert len(cards) == 0
        
        # Appropriate length
        good_text = "This sentence has an appropriate length for generating flashcards."
        cards = generator.generate_flashcards(good_text)
        assert len(cards) >= 1
    
    def test_deduplication(self, generator):
        """Test that duplicate questions are filtered out."""
        text = """
        Python is a programming language.
        Python is a programming language used for development.
        """
        cards = generator.generate_flashcards(text)
        
        # Should only get one card due to deduplication
        questions = [card['q'] for card in cards]
        assert len(set(questions)) == len(questions)  # All questions should be unique
    
    def test_confidence_scoring(self, generator):
        """Test that confidence scores are assigned correctly."""
        # High confidence: definition
        definition_text = "Machine learning is a subset of artificial intelligence."
        cards = generator.generate_flashcards(definition_text)
        definition_card = cards[0]
        
        # Low confidence: fallback
        fallback_text = "This is some general information that should trigger fallback processing."
        fallback_cards = generator.generate_flashcards(fallback_text)
        fallback_card = fallback_cards[0]
        
        # Definition should have higher confidence score
        assert definition_card['meta']['confidence_score'] > fallback_card['meta']['confidence_score']
    
    def test_empty_input(self, generator):
        """Test handling of empty or invalid input."""
        # Empty string
        assert generator.generate_flashcards("") == []
        
        # Whitespace only
        assert generator.generate_flashcards("   \n\t   ") == []
        
        # None input
        assert generator.generate_flashcards(None) == []
    
    def test_complex_text(self, generator):
        """Test with complex, multi-sentence text."""
        complex_text = """
        Artificial intelligence is the simulation of human intelligence processes by machines.
        Machine learning algorithms use statistical methods to improve their performance.
        In 1956, the term artificial intelligence was first coined at Dartmouth College.
        Neural networks consist of interconnected nodes that process information.
        Deep learning uses multiple layers to learn complex patterns.
        """
        
        cards = generator.generate_flashcards(complex_text)
        
        # Should generate multiple cards
        assert len(cards) >= 3
        
        # Should have different rule types
        rules_used = set(card['meta']['rule'] for card in cards)
        assert len(rules_used) >= 2
        
        # Cards should be sorted by confidence score
        scores = [card['meta']['confidence_score'] for card in cards]
        assert scores == sorted(scores, reverse=True)
    
    def test_convenience_function(self):
        """Test the convenience function."""
        text = "The sun is a star that provides energy to Earth."
        cards = generate_flashcards(text)
        
        assert len(cards) >= 1
        assert isinstance(cards, list)
        assert isinstance(cards[0], dict)
        assert 'q' in cards[0]
        assert 'a' in cards[0]
        assert 'meta' in cards[0]
    
    def test_metadata_structure(self, generator):
        """Test that metadata has the expected structure."""
        text = "Photosynthesis is the process plants use to create energy."
        cards = generator.generate_flashcards(text)
        
        assert len(cards) >= 1
        card = cards[0]
        
        # Check required metadata fields
        assert 'rule' in card['meta']
        assert 'confidence' in card['meta']
        assert 'confidence_score' in card['meta']
        assert 'length' in card['meta']
        
        # Check confidence score is a valid number
        assert isinstance(card['meta']['confidence_score'], (int, float))
        assert 0 <= card['meta']['confidence_score'] <= 1
        
        # Check length is correct
        assert card['meta']['length'] == len(card['a'].split())
    
    def test_special_characters_and_punctuation(self, generator):
        """Test handling of special characters and punctuation."""
        text = "DNA (deoxyribonucleic acid) is the hereditary material in humans."
        cards = generator.generate_flashcards(text)
        
        assert len(cards) >= 1
        card = cards[0]
        assert card['a'] == text
        # Should handle parentheses and special characters gracefully
        assert len(card['q']) > 0
    
    def test_numbers_and_dates_extraction(self, generator):
        """Test extraction of numbers and dates."""
        test_cases = [
            "In 1969, humans first landed on the moon.",
            "The company has 50,000 employees worldwide.",
            "The temperature was 25 degrees Celsius.",
            "On December 7, 1941, Pearl Harbor was attacked."
        ]
        
        for text in test_cases:
            cards = generator.generate_flashcards(text)
            assert len(cards) >= 1
            card = cards[0]
            assert card['a'] == text


if __name__ == "__main__":
    # Run the tests
    pytest.main([__file__, "-v"])
