"""
AI-Powered Flashcards - Streamlit Application
Main application file for the flashcard generator web interface.
"""

import streamlit as st
import pandas as pd
import io
import csv
from typing import List, Dict
from fuzzywuzzy import fuzz
import re
from lib.generator import FlashcardGenerator, generate_flashcards
import spacy
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")


# Page configuration
st.set_page_config(
    page_title="AI-Powered Flashcards",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize session state
if 'flashcards' not in st.session_state:
    st.session_state.flashcards = []
if 'current_card_index' not in st.session_state:
    st.session_state.current_card_index = 0
if 'show_answer' not in st.session_state:
    st.session_state.show_answer = False
if 'review_mode' not in st.session_state:
    st.session_state.review_mode = False
if 'shuffle_cards' not in st.session_state:
    st.session_state.shuffle_cards = False
if 'user_spoken_answer' not in st.session_state:
    st.session_state.user_spoken_answer = ""
if 'answer_evaluation' not in st.session_state:
    st.session_state.answer_evaluation = None
if 'speech_recording' not in st.session_state:
    st.session_state.speech_recording = False

def normalize_text(text: str) -> str:
    """Normalize text for comparison by removing punctuation and converting to lowercase."""
    text = re.sub(r'[^\w\s]', '', text.lower())
    text = re.sub(r'\s+', ' ', text.strip())
    return text

def evaluate_answer(spoken_answer: str, correct_answer: str) -> Dict[str, any]:
    """Evaluate if the spoken answer matches the correct answer."""
    if not spoken_answer or not spoken_answer.strip():
        return {
            'is_correct': False,
            'similarity': 0,
            'feedback': 'No answer detected. Please try speaking again.'
        }
    
    # Normalize both answers
    spoken_normalized = normalize_text(spoken_answer)
    correct_normalized = normalize_text(correct_answer)
    
    # Calculate similarity using different methods
    ratio_similarity = fuzz.ratio(spoken_normalized, correct_normalized)
    partial_similarity = fuzz.partial_ratio(spoken_normalized, correct_normalized)
    token_similarity = fuzz.token_sort_ratio(spoken_normalized, correct_normalized)
    
    # Use the highest similarity score
    max_similarity = max(ratio_similarity, partial_similarity, token_similarity)
    
    # Determine if answer is correct based on similarity threshold
    is_correct = max_similarity >= 70  # 70% similarity threshold
    
    if is_correct:
        if max_similarity >= 90:
            feedback = "Excellent! Perfect answer! 🎉"
        elif max_similarity >= 80:
            feedback = "Great job! Very close! ✅"
        else:
            feedback = "Good! Close enough! 👍"
    else:
        if max_similarity >= 50:
            feedback = f"Not quite right, but you're on the right track. Similarity: {max_similarity}%"
        else:
            feedback = f"Incorrect. Please try again. Similarity: {max_similarity}%"
    
    return {
        'is_correct': is_correct,
        'similarity': max_similarity,
        'feedback': feedback,
        'spoken_answer': spoken_answer,
        'correct_answer': correct_answer
    }

def reset_speech_state():
    """Reset speech recognition state."""
    st.session_state.user_spoken_answer = ""
    st.session_state.answer_evaluation = None
    st.session_state.speech_recording = False

def reset_card_state():
    """Reset card viewing state"""
    st.session_state.current_card_index = 0
    st.session_state.show_answer = False
    reset_speech_state()

def next_card():
    """Navigate to next card"""
    if st.session_state.flashcards:
        st.session_state.current_card_index = (st.session_state.current_card_index + 1) % len(st.session_state.flashcards)
        st.session_state.show_answer = False
        reset_speech_state()

def prev_card():
    """Navigate to previous card"""
    if st.session_state.flashcards:
        st.session_state.current_card_index = (st.session_state.current_card_index - 1) % len(st.session_state.flashcards)
        st.session_state.show_answer = False
        reset_speech_state()

def toggle_answer():
    """Toggle answer visibility"""
    st.session_state.show_answer = not st.session_state.show_answer

def create_anki_export(flashcards: List[Dict[str, str]]) -> str:
    """Create Anki-compatible TSV format"""
    output = io.StringIO()
    writer = csv.writer(output, delimiter='\t', quoting=csv.QUOTE_MINIMAL)
    
    for card in flashcards:
        # Clean up question and answer for Anki
        question = card['q'].strip()
        answer = card['a'].strip()
        writer.writerow([question, answer])
    
    return output.getvalue()

def create_csv_export(flashcards: List[Dict[str, str]]) -> str:
    """Create standard CSV format"""
    output = io.StringIO()
    writer = csv.writer(output, quoting=csv.QUOTE_MINIMAL)
    
    # Write header
    writer.writerow(['Question', 'Answer', 'Confidence', 'Rule', 'Length'])
    
    for card in flashcards:
        writer.writerow([
            card['q'].strip(),
            card['a'].strip(),
            card['meta'].get('confidence', 'medium'),
            card['meta'].get('rule', 'unknown'),
            card['meta'].get('length', 0)
        ])
    
    return output.getvalue()

# Main title
st.title("🧠 AI-Powered Flashcards")
st.markdown("Transform your study notes into interactive flashcards using AI-powered natural language processing.")

# Sidebar for input
with st.sidebar:
    st.header("📝 Input Your Study Material")
    
    # Input method selection
    input_method = st.radio("Choose input method:", ["Paste Text", "Upload File"])
    
    study_text = ""
    
    if input_method == "Paste Text":
        study_text = st.text_area(
            "Paste your study notes here:",
            height=200,
            placeholder="Paste your study material here. The AI will automatically generate flashcards from your content...",
            help="Maximum 30,000 characters"
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload a text file:",
            type=['txt'],
            help="Upload a .txt file containing your study material"
        )
        
        if uploaded_file is not None:
            try:
                study_text = str(uploaded_file.read(), "utf-8")
                st.success(f"File uploaded successfully! ({len(study_text)} characters)")
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
    
    # Character limit check
    if study_text and len(study_text) > 30000:
        st.error(f"Text too long ({len(study_text)} characters). Please limit to 30,000 characters.")
        study_text = study_text[:30000]
        st.warning("Text has been truncated to 30,000 characters.")
    
    # Card limit slider
    max_cards = st.slider(
        "Maximum number of cards:",
        min_value=5,
        max_value=100,
        value=20,
        step=5,
        help="Limit the number of flashcards generated"
    )
    
    # Generate button
    if st.button("🚀 Generate Flashcards", type="primary"):
        if not study_text.strip():
            st.error("Please provide some study material first!")
        else:
            with st.spinner("Analyzing your notes and generating flashcards..."):
                try:
                    # Generate flashcards
                    flashcards = generate_flashcards(study_text)
                    
                    if flashcards:
                        # Limit cards and sort by confidence
                        flashcards = sorted(flashcards, key=lambda x: x['meta'].get('confidence_score', 0), reverse=True)
                        flashcards = flashcards[:max_cards]
                        
                        st.session_state.flashcards = flashcards
                        reset_card_state()
                        
                        st.success(f"Generated {len(flashcards)} flashcards!")
                        st.rerun()
                    else:
                        st.warning("No flashcards could be generated from this text. Try adding more detailed content with definitions, explanations, or facts.")
                        
                except Exception as e:
                    st.error(f"Error generating flashcards: {str(e)}")
    
    # Settings
    st.header("⚙️ Settings")
    
    st.session_state.review_mode = st.checkbox(
        "Review Mode",
        value=st.session_state.review_mode,
        help="Auto-advance after showing answer"
    )
    
    if st.checkbox(
        "Shuffle Cards",
        value=st.session_state.shuffle_cards,
        help="Randomize card order"
    ):
        if not st.session_state.shuffle_cards and st.session_state.flashcards:
            import random
            random.shuffle(st.session_state.flashcards)
            reset_card_state()
        st.session_state.shuffle_cards = True
    else:
        st.session_state.shuffle_cards = False

# Main content area
if not st.session_state.flashcards:
    # Welcome message
    st.markdown("""
    ## Welcome to AI-Powered Flashcards! 👋
    
    This application uses advanced natural language processing to automatically generate flashcards from your study material.
    
    ### How it works:
    1. **Input your material** - Paste text or upload a .txt file in the sidebar
    2. **AI analysis** - Our system analyzes your content using spaCy NLP
    3. **Smart generation** - Flashcards are created using intelligent rules:
       - **Definitions**: "X is Y" patterns
       - **Subject-Verb-Object**: Action relationships
       - **Processes**: "X uses/includes Y" patterns  
       - **Facts & Dates**: Named entities and numbers
       - **Key concepts**: Important information extraction
    4. **Interactive study** - Review with our card interface
    5. **Export options** - Download for Anki or other platforms
    
    ### Features:
    - 🧠 **Smart AI Processing** - Multiple extraction rules for comprehensive coverage
    - 📊 **Confidence Scoring** - Cards ranked by quality and relevance  
    - 🔄 **Interactive Review** - Navigation, progress tracking, review modes
    - 📤 **Export Ready** - Anki TSV and CSV formats supported
    - 🎯 **Customizable** - Adjust card limits and review settings
    
    **Get started by adding your study material in the sidebar!**
    """)
else:
    # Display flashcards
    total_cards = len(st.session_state.flashcards)
    current_index = st.session_state.current_card_index
    current_card = st.session_state.flashcards[current_index]
    
    # Progress bar
    progress = (current_index + 1) / total_cards
    st.progress(progress, text=f"Card {current_index + 1} of {total_cards}")
    
    # Card container with styling
    card_container = st.container()
    
    with card_container:
        # Question
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 15px;
            margin: 1rem 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        ">
            <h3 style="color: white; margin: 0; text-align: center;">Question</h3>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div style="
            background: white;
            padding: 2rem;
            border-radius: 10px;
            border: 2px solid #e1e5e9;
            margin: 1rem 0 2rem 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
            min-height: 100px;
            display: flex;
            align-items: center;
            justify-content: center;
        ">
            <h4 style="margin: 0; text-align: center; color: #2c3e50;">{current_card['q']}</h4>
        </div>
        """, unsafe_allow_html=True)
        
        # Answer section
        if st.session_state.show_answer:
            st.markdown("""
            <div style="
                background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
                padding: 2rem;
                border-radius: 15px;
                margin: 1rem 0;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            ">
                <h3 style="color: white; margin: 0; text-align: center;">Answer</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div style="
                background: white;
                padding: 2rem;
                border-radius: 10px;
                border: 2px solid #e1e5e9;
                margin: 1rem 0 2rem 0;
                box-shadow: 0 2px 10px rgba(0,0,0,0.05);
                min-height: 80px;
                display: flex;
                align-items: center;
                justify-content: center;
            ">
                <p style="margin: 0; text-align: center; color: #2c3e50; font-size: 1.1em;">{current_card['a']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Card metadata
            confidence = current_card['meta'].get('confidence', 'medium')
            rule = current_card['meta'].get('rule', 'unknown')
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Confidence:** {confidence.title()}")
            with col2:
                st.markdown(f"**Rule:** {rule.replace('_', ' ').title()}")
    
    # Speech Recognition Section
    st.markdown("---")
    st.subheader("🎤 Voice Answer")
    
    # Add JavaScript for speech recognition with proper Streamlit integration
    st.markdown("""
    <script>
    let recognition;
    let isRecording = false;
    
    function initSpeechRecognition() {
        if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
            recognition = new SpeechRecognition();
            recognition.continuous = false;
            recognition.interimResults = false;
            recognition.lang = 'en-US';
            
            recognition.onstart = function() {
                isRecording = true;
                updateMicStatus('🔴 Listening...');
                document.getElementById('mic-button').disabled = true;
                document.getElementById('mic-button').innerHTML = '🔴 Recording...';
            };
            
            recognition.onresult = function(event) {
                const transcript = event.results[0][0].transcript;
                updateSpeechInput(transcript);
            };
            
            recognition.onerror = function(event) {
                console.error('Speech recognition error:', event.error);
                updateMicStatus('❌ Error: ' + event.error);
                resetMicButton();
            };
            
            recognition.onend = function() {
                updateMicStatus('🎤 Ready');
                resetMicButton();
            };
        } else {
            updateMicStatus('❌ Speech recognition not supported');
            document.getElementById('mic-button').disabled = true;
        }
    }
    
    function updateMicStatus(status) {
        const statusElement = document.getElementById('mic-status');
        if (statusElement) {
            statusElement.innerHTML = status;
        }
    }
    
    function resetMicButton() {
        const button = document.getElementById('mic-button');
        if (button) {
            button.disabled = false;
            button.innerHTML = '🎤 Start Recording';
        }
        isRecording = false;
    }
    
    function updateSpeechInput(transcript) {
        // Find the Streamlit text input element
        const textInputs = document.querySelectorAll('input[type="text"]');
        let speechInput = null;
        
        // Look for the speech input specifically
        for (let input of textInputs) {
            if (input.placeholder && input.placeholder.includes('microphone')) {
                speechInput = input;
                break;
            }
        }
        
        if (speechInput) {
            // Update the input value
            speechInput.value = transcript;
            
            // Trigger change events to notify Streamlit
            speechInput.dispatchEvent(new Event('input', { bubbles: true }));
            speechInput.dispatchEvent(new Event('change', { bubbles: true }));
            
            // Focus and blur to ensure Streamlit detects the change
            speechInput.focus();
            speechInput.blur();
            
            updateMicStatus('✅ Speech captured: "' + transcript + '"');
        } else {
            updateMicStatus('❌ Could not find input field');
        }
    }
    
    function startRecording() {
        if (recognition && !isRecording) {
            recognition.start();
        }
    }
    
    function stopRecording() {
        if (recognition && isRecording) {
            recognition.stop();
        }
    }
    
    // Initialize when page loads and re-initialize on Streamlit updates
    function initialize() {
        initSpeechRecognition();
    }
    
    // Multiple initialization points to handle Streamlit's dynamic loading
    window.addEventListener('load', initialize);
    document.addEventListener('DOMContentLoaded', initialize);
    
    // Re-initialize after Streamlit updates
    const observer = new MutationObserver(function(mutations) {
        mutations.forEach(function(mutation) {
            if (mutation.type === 'childList') {
                // Check if mic button was added
                const micButton = document.getElementById('mic-button');
                if (micButton && !micButton.onclick) {
                    initSpeechRecognition();
                }
            }
        });
    });
    
    observer.observe(document.body, {
        childList: true,
        subtree: true
    });
    </script>
    
    <div style="text-align: center; margin: 1rem 0;">
        <button id="mic-button" onclick="startRecording()" style="
            background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
            color: white;
            border: none;
            padding: 1rem 2rem;
            border-radius: 50px;
            font-size: 1.2em;
            cursor: pointer;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            transition: transform 0.2s;
            margin-bottom: 1rem;
        ">🎤 Start Recording</button>
        <br>
        <div id="mic-status" style="font-weight: bold; color: #666; margin-top: 0.5rem;">🎤 Ready</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Speech input and evaluation
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_answer = st.text_input(
            "Your spoken answer will appear here:",
            value=st.session_state.user_spoken_answer,
            placeholder="Click the microphone button above to start recording your answer...",
            key=f"speech_input_{st.session_state.current_card_index}"
        )
        
        # Update session state if text input changes
        if user_answer != st.session_state.user_spoken_answer:
            st.session_state.user_spoken_answer = user_answer
    
    with col2:
        if st.button("✅ Check Answer", key="check_answer"):
            if st.session_state.user_spoken_answer:
                evaluation = evaluate_answer(
                    st.session_state.user_spoken_answer,
                    current_card['a']
                )
                st.session_state.answer_evaluation = evaluation
                st.rerun()
            else:
                st.error("Please record or type your answer first!")
    
    # Display answer evaluation
    if st.session_state.answer_evaluation:
        eval_result = st.session_state.answer_evaluation
        
        if eval_result['is_correct']:
            st.success(eval_result['feedback'])
        else:
            st.error(eval_result['feedback'])
        
        # Show similarity score and details
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Similarity Score", f"{eval_result['similarity']}%")
        with col2:
            if eval_result['similarity'] >= 70:
                st.metric("Result", "✅ Correct")
            else:
                st.metric("Result", "❌ Try Again")
        
        # Show comparison
        with st.expander("Answer Comparison"):
            st.write("**Your Answer:**", eval_result['spoken_answer'])
            st.write("**Correct Answer:**", eval_result['correct_answer'])
    
    # Navigation buttons
    st.markdown("---")
    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    
    with col1:
        st.button("⬅️ Previous", on_click=prev_card, disabled=total_cards <= 1)
    
    with col2:
        if st.session_state.show_answer:
            st.button("🙈 Hide Answer", on_click=toggle_answer)
        else:
            st.button("👁️ Show Answer", on_click=toggle_answer)
    
    with col3:
        if st.session_state.review_mode and st.session_state.show_answer:
            if st.button("➡️ Next (Auto)", on_click=next_card):
                st.session_state.show_answer = False
        else:
            st.button("➡️ Next", on_click=next_card, disabled=total_cards <= 1)
    
    with col4:
        if st.button("🔄 Reset"):
            reset_card_state()
            st.rerun()
    
    # Export section
    st.markdown("---")
    st.subheader("📤 Export Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Anki export
        anki_data = create_anki_export(st.session_state.flashcards)
        st.download_button(
            label="📥 Download for Anki (TSV)",
            data=anki_data,
            file_name="flashcards_anki.tsv",
            mime="text/tab-separated-values",
            help="Tab-separated format for Anki import"
        )
    
    with col2:
        # CSV export
        csv_data = create_csv_export(st.session_state.flashcards)
        st.download_button(
            label="📊 Download as CSV",
            data=csv_data,
            file_name="flashcards_detailed.csv",
            mime="text/csv",
            help="Detailed CSV with metadata"
        )
    
    # Statistics
    st.markdown("---")
    st.subheader("📊 Statistics")
    
    # Confidence distribution
    confidence_counts = {}
    rule_counts = {}
    
    for card in st.session_state.flashcards:
        conf = card['meta'].get('confidence', 'medium')
        rule = card['meta'].get('rule', 'unknown')
        
        confidence_counts[conf] = confidence_counts.get(conf, 0) + 1
        rule_counts[rule] = rule_counts.get(rule, 0) + 1
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Confidence Distribution:**")
        for conf, count in sorted(confidence_counts.items()):
            percentage = (count / total_cards) * 100
            st.markdown(f"- {conf.title()}: {count} cards ({percentage:.1f}%)")
    
    with col2:
        st.markdown("**Rule Distribution:**")
        for rule, count in sorted(rule_counts.items()):
            percentage = (count / total_cards) * 100
            display_rule = rule.replace('_', ' ').title()
            st.markdown(f"- {display_rule}: {count} cards ({percentage:.1f}%)")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; padding: 1rem;">
        Made by Aleesha "Cherry" Shakeel 
    </div>
    """, 
    unsafe_allow_html=True
)
