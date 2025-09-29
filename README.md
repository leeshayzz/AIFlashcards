# 🧠 AI-Powered Flashcards

An intelligent flashcard generator that automatically converts your study notes into interactive Q&A pairs using advanced natural language processing with spaCy.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![spaCy](https://img.shields.io/badge/spaCy-3.0+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🚀 Live Demo

**[Try the live application here](https://your-replit-url.replit.app)** *(Replit URL will be provided after deployment)*

## ✨ Features

- **🧠 Smart AI Processing** - Multiple extraction rules for comprehensive coverage
- **📊 Confidence Scoring** - Cards ranked by quality and relevance  
- **🔄 Interactive Review** - Navigation, progress tracking, review modes
- **📤 Export Ready** - Anki TSV and CSV formats supported
- **🎯 Customizable** - Adjust card limits and review settings
- **🛡️ Robust** - Input sanitization and error handling

## 🛠️ How It Works

The application uses five intelligent rules to extract flashcard content:

### 1. **Definition Rule** (High Confidence)
- **Pattern**: "X is Y", "X means Y", "X refers to Y"
- **Example**: "Photosynthesis is the process by which plants convert sunlight into energy."
- **Output**: Q: "What is photosynthesis?" A: [original sentence]

### 2. **Subject-Verb-Object Rule** (High Confidence)
- **Pattern**: Uses spaCy dependency parsing to identify SVO relationships
- **Example**: "The heart pumps blood throughout the body."
- **Output**: Q: "What does the heart pump?" A: [original sentence]

### 3. **Action Rule** (Medium Confidence)
- **Pattern**: "X uses Y", "X includes Y", "X consists of Y"
- **Example**: "A compiler translates source code into machine code."
- **Output**: Q: "What does a compiler translate?" A: [original sentence]

### 4. **Named Entity Rule** (Medium Confidence)
- **Pattern**: Sentences with dates, numbers, or named entities
- **Example**: "In 2020, company X launched product Y."
- **Output**: Q: "When did company X launch product Y?" A: [original sentence]

### 5. **Fallback Rule** (Low Confidence)
- **Pattern**: Any sentence 6-40 words that doesn't match other rules
- **Example**: Any general statement
- **Output**: Q: "What is the main idea about [subject]?" A: [original sentence]

## 🏃‍♂️ Quick Start

### Prerequisites

```bash
pip install streamlit spacy pandas pytest
python -m spacy download en_core_web_sm
