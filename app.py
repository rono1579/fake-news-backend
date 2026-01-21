# app.py
from flask import Flask, request, jsonify
import joblib
import math
import numpy as np
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer
from utils.helpers import PATTERN_INDICATORS

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

app = Flask(__name__)

# Load the complete pipeline
model = joblib.load("models/fake_news_pipeline_20251011_060635.pkl")

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# More sophisticated pattern detection

def analyze_contextual_patterns(text):
    """Analyze text using contextual patterns and combinations"""
    text_lower = text.lower()
    sentences = sent_tokenize(text)
    
    analysis = {
        'pattern_scores': {},
        'sentence_analysis': [],
        'context_indicators': [],
        'linguistic_features': {},
        'risk_factors': [],
        'credibility_factors': []
    }
    
    # Analyze each sentence for patterns
    for i, sentence in enumerate(sentences):
        sentence_lower = sentence.lower()
        sentence_analysis = {
            'sentence_num': i,
            'text': sentence,
            'patterns_found': [],
            'sentence_risk_score': 0,
            'sentence_credibility_score': 0
        }
        
        # Check for problematic patterns
        for pattern_type, patterns in PATTERN_INDICATORS.items():
            for pattern in patterns:
                matches = re.findall(pattern, sentence_lower)
                if matches:
                    sentence_analysis['patterns_found'].append({
                        'type': pattern_type,
                        'pattern': pattern,
                        'matches': matches
                    })
                    
                    # Score based on pattern type and context
                    if pattern_type in ['overly_absolute_claims', 'conspiracy_patterns']:
                        sentence_analysis['sentence_risk_score'] += 2
                    elif pattern_type in ['urgency_manipulation', 'emotional_manipulation']:
                        sentence_analysis['sentence_risk_score'] += 1
                    elif pattern_type == 'credible_indicators':
                        sentence_analysis['sentence_credibility_score'] += 2
        
        analysis['sentence_analysis'].append(sentence_analysis)
    
    # Analyze overall text structure and coherence
    analysis.update(analyze_text_coherence(text))
    
    # Calculate overall scores
    total_risk = sum(s['sentence_risk_score'] for s in analysis['sentence_analysis'])
    total_credibility = sum(s['sentence_credibility_score'] for s in analysis['sentence_analysis'])
    
    analysis['overall_risk_score'] = min(100, total_risk * 10)
    analysis['overall_credibility_score'] = min(100, total_credibility * 10)
    
    # Generate contextual indicators
    analysis['context_indicators'] = generate_contextual_indicators(analysis)
    
    return analysis

def analyze_text_coherence(text):
    """Analyze text coherence, structure, and writing quality"""
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())
    
    # Remove stopwords for content analysis
    stop_words = set(stopwords.words('english'))
    content_words = [word for word in words if word.isalpha() and word not in stop_words]
    
    features = {
        'readability_metrics': {},
        'coherence_indicators': [],
        'quality_indicators': []
    }
    
    # Basic readability metrics
    features['readability_metrics'] = {
        'sentence_count': len(sentences),
        'word_count': len(words),
        'avg_sentence_length': len(words) / len(sentences) if sentences else 0,
        'content_word_ratio': len(content_words) / len(words) if words else 0
    }
    
    # Coherence analysis
    if len(sentences) > 1:
        # Check for logical connectors
        connectors = ['however', 'therefore', 'furthermore', 'consequently', 'additionally']
        connector_count = sum(1 for word in words if word in connectors)
        if connector_count > 0:
            features['coherence_indicators'].append("Uses logical connectors")
            features['quality_indicators'].append("Well-structured argument")
        else:
            features['coherence_indicators'].append("Limited use of logical connectors")
    
    # Evidence and citation patterns
    evidence_indicators = [
        'according to', 'study shows', 'research indicates', 'data suggests',
        'experts say', 'scientists found'
    ]
    evidence_count = sum(1 for indicator in evidence_indicators if indicator in text.lower())
    if evidence_count > 0:
        features['quality_indicators'].append(f"References evidence ({evidence_count} instances)")
    else:
        features['risk_factors'] = ["No evidence or sources cited"]
    
    # Emotional vs factual balance
    sentiment = sia.polarity_scores(text)
    if abs(sentiment['compound']) > 0.5:
        features['coherence_indicators'].append("Strong emotional tone")
    else:
        features['coherence_indicators'].append("Neutral/factual tone")
    
    return features

def generate_contextual_indicators(analysis):
    """Generate meaningful contextual indicators based on pattern combinations"""
    indicators = []
    
    sentence_analyses = analysis['sentence_analysis']
    
    # Look for problematic combinations
    absolute_claims_count = 0
    emotional_claims_count = 0
    credible_indicators_count = 0
    
    for sent_analysis in sentence_analyses:
        for pattern in sent_analysis['patterns_found']:
            if pattern['type'] == 'overly_absolute_claims':
                absolute_claims_count += 1
            elif pattern['type'] in ['emotional_manipulation', 'urgency_manipulation']:
                emotional_claims_count += 1
            elif pattern['type'] == 'credible_indicators':
                credible_indicators_count += 1
    
    # Generate contextual warnings
    if absolute_claims_count > 2 and credible_indicators_count == 0:
        indicators.append({
            'type': 'warning',
            'message': 'Multiple absolute claims without supporting evidence',
            'severity': 'high'
        })
    
    if emotional_claims_count > absolute_claims_count:
        indicators.append({
            'type': 'warning', 
            'message': 'More emotional language than factual claims',
            'severity': 'medium'
        })
    
    if credible_indicators_count > 0 and absolute_claims_count == 0:
        indicators.append({
            'type': 'positive',
            'message': 'References credible sources with measured claims',
            'severity': 'high'
        })
    
    # Check sentence coherence
    readability = analysis.get('readability_metrics', {})
    if readability.get('avg_sentence_length', 0) > 25:
        indicators.append({
            'type': 'neutral',
            'message': 'Complex sentence structure may affect clarity',
            'severity': 'low'
        })
    
    return indicators

def generate_sophisticated_reasoning(prediction, confidence, pattern_analysis, text):
    """Generate nuanced reasoning based on contextual analysis"""
    
    reasoning = {
        'prediction_basis': 'combination_of_factors',
        'key_insights': [],
        'contextual_analysis': [],
        'verification_suggestions': [],
        'confidence_assessment': assess_confidence_level(confidence, pattern_analysis)
    }
    
    # Base prediction explanation
    if prediction == 1:  # Fake
        reasoning['prediction_explanation'] = "The content exhibits multiple characteristics associated with unreliable information."
    else:  # Real
        reasoning['prediction_explanation'] = "The content demonstrates features commonly found in credible reporting."
    
    # Add contextual insights
    risk_score = pattern_analysis.get('overall_risk_score', 0)
    credibility_score = pattern_analysis.get('overall_credibility_score', 0)
    
    if risk_score > 60:
        reasoning['key_insights'].append("High pattern-based risk score detected")
    if credibility_score > 60:
        reasoning['key_insights'].append("Strong credibility indicators present")
    
    # Add specific contextual analysis
    for indicator in pattern_analysis.get('context_indicators', []):
        reasoning['contextual_analysis'].append({
            'type': indicator['type'],
            'message': indicator['message'],
            'severity': indicator.get('severity', 'medium')
        })
    
    # Add quality indicators
    for indicator in pattern_analysis.get('quality_indicators', []):
        reasoning['key_insights'].append(f"Quality indicator: {indicator}")
    
    # Add risk factors
    for risk in pattern_analysis.get('risk_factors', []):
        reasoning['contextual_analysis'].append({
            'type': 'risk',
            'message': risk,
            'severity': 'medium'
        })
    
    # Generate verification suggestions based on content type
    reasoning['verification_suggestions'] = generate_verification_suggestions(text, pattern_analysis)
    
    return reasoning

def assess_confidence_level(confidence, pattern_analysis):
    """Assess confidence level based on model confidence and pattern consistency"""
    base_confidence = 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low'
    
    # Adjust based on pattern analysis consistency
    risk_score = pattern_analysis.get('overall_risk_score', 0)
    credibility_score = pattern_analysis.get('overall_credibility_score', 0)
    
    if abs(risk_score - credibility_score) > 40:
        # Clear pattern direction
        return f"{base_confidence}_consistent_patterns"
    elif risk_score > 40 and credibility_score > 40:
        # Mixed signals
        return f"{base_confidence}_mixed_indicators"
    else:
        return base_confidence

def generate_verification_suggestions(text, pattern_analysis):
    """Generate specific verification suggestions based on content analysis"""
    suggestions = []
    text_lower = text.lower()
    
    # Medical/health claims
    medical_terms = ['cure', 'treatment', 'vaccine', 'disease', 'health', 'medical']
    if any(term in text_lower for term in medical_terms):
        suggestions.extend([
            "Verify with official health organizations (WHO, CDC)",
            "Check peer-reviewed medical journals",
            "Consult healthcare professionals"
        ])
    
    # Scientific claims
    science_terms = ['study', 'research', 'scientists', 'discover']
    if any(term in text_lower for term in science_terms):
        suggestions.extend([
            "Check the original research publication",
            "Verify with reputable scientific institutions",
            "Look for peer review and replication"
        ])
    
    # General verification
    suggestions.extend([
        "Cross-reference with multiple credible sources",
        "Check the date and context of information",
        "Verify author and publisher credibility"
    ])
    
    return suggestions[:3]  # Return top 3 most relevant suggestions

def analyze_text_features(text):
    """Analyze various features of the text that indicate fake vs real news"""
    text_lower = text.lower()
    
    features = {
        'sensational_score': 0,
        'conspiracy_score': 0,
        'health_claim_score': 0,
        'emotional_score': 0,
        'credible_score': 0,
        'measured_language_score': 0,
        'specific_details_score': 0,
        'sentiment_analysis': {},
        'text_statistics': {},
        'detected_indicators': []
    }
    
    # Check for fake news indicators
    for category, words in FAKE_NEWS_INDICATORS.items():
        for word in words:
            if word in text_lower:
                features[f"{category.split('_')[0]}_score"] += 1
                features['detected_indicators'].append({
                    'type': 'warning',
                    'category': category,
                    'indicator': word,
                    'message': f"Contains {category.replace('_', ' ')}: '{word}'"
                })
    
    # Check for real news indicators
    for category, phrases in REAL_NEWS_INDICATORS.items():
        for phrase in phrases:
            if phrase in text_lower:
                features[f"{category.split('_')[0]}_score"] += 1
                features['detected_indicators'].append({
                    'type': 'positive',
                    'category': category,
                    'indicator': phrase,
                    'message': f"Contains {category.replace('_', ' ')}: '{phrase}'"
                })
    
    # Sentiment analysis
    sentiment = sia.polarity_scores(text)
    features['sentiment_analysis'] = sentiment
    
    # Text statistics
    words = word_tokenize(text)
    features['text_statistics'] = {
        'word_count': len(words),
        'avg_word_length': np.mean([len(word) for word in words if word.isalpha()]),
        'exclamation_count': text.count('!'),
        'question_count': text.count('?'),
        'capital_ratio': sum(1 for char in text if char.isupper()) / len(text) if text else 0
    }
    
    # Calculate overall risk score (0-100)
    risk_factors = (
        features['sensational_score'] * 3 +
        features['conspiracy_score'] * 4 +
        features['health_claim_score'] * 3 +
        features['emotional_score'] * 2 +
        (features['text_statistics']['exclamation_count'] > 2) * 2 +
        (features['text_statistics']['capital_ratio'] > 0.3) * 2
    )
    
    credibility_factors = (
        features['credible_score'] * 3 +
        features['measured_language_score'] * 2 +
        features['specific_details_score'] * 2
    )
    
    features['risk_score'] = min(100, max(0, risk_factors * 5))
    features['credibility_score'] = min(100, max(0, credibility_factors * 10))
    
    return features

def _safe_confidence(model, text, predicted_label):
    """Return a confidence score between 0 and 1 for the prediction."""
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([text])
            if hasattr(model, "classes_"):
                try:
                    cls_idx = list(model.classes_).index(predicted_label)
                    return float(probs[0][cls_idx])
                except ValueError:
                    return float(probs[0].max())
            return float(probs[0].max())

        if hasattr(model, "decision_function"):
            dec = model.decision_function([text])
            if np.ndim(dec) == 1 or (np.ndim(dec) == 2 and np.shape(dec)[1] == 1):
                val = float(np.ravel(dec)[0])
                return 1.0 / (1.0 + math.exp(-val))
            dec_arr = np.asarray(dec)
            exps = np.exp(dec_arr - np.max(dec_arr, axis=1, keepdims=True))
            probs = exps / np.sum(exps, axis=1, keepdims=True)
            return float(probs[0].max())

    except Exception as e:
        print(f"Confidence calculation error: {e}")
        return None

@app.route("/api/detect-fake-news", methods=["POST"])
def detect_fake_news():
    data = request.get_json(silent=True)
    if not data or not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload"}), 400

    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Text is required"}), 400

    try:
        # Get model prediction
        prediction = model.predict([text])[0]
        confidence = _safe_confidence(model, text, prediction)
        
        if confidence is None:
            confidence = 0.0

        # Analyze contextual patterns
        pattern_analysis = analyze_contextual_patterns(text)
        
        # Generate sophisticated reasoning
        reasoning = generate_sophisticated_reasoning(prediction, confidence, pattern_analysis, text)
        
        # Prepare response
        label = prediction.item() if hasattr(prediction, "item") else prediction
        label_map = {0: "real", 1: "fake"}
        readable_label = label_map.get(label, "unknown")

        result = {
            "label": label,
            "readable_label": readable_label,
            "confidence": round(float(confidence), 2),
            "reasoning": reasoning,
            "pattern_analysis": {
                "risk_score": pattern_analysis['overall_risk_score'],
                "credibility_score": pattern_analysis['overall_credibility_score'],
                "key_indicators": pattern_analysis['context_indicators'],
                "readability_metrics": pattern_analysis.get('readability_metrics', {})
            }
        }
        
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": "Internal server error", "details": str(e)}), 500

@app.route("/")
def home():
    return "<p>Fake News Detection API with Reasoning</p>"

@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    try:
        test_text = "This is a test news article"
        prediction = model.predict([test_text])[0]
        return jsonify({
            "status": "healthy",
            "model_loaded": True,
            "test_prediction": int(prediction)
        })
    except Exception as e:
        return jsonify({
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e)
        }), 500

@app.route("/api/analyze-text", methods=["POST"])
def analyze_text_only():
    """Endpoint to analyze text features without model prediction"""
    data = request.get_json(silent=True)
    if not data or not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload"}), 400

    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Text is required"}), 400

    try:
        features = analyze_text_features(text)
        return jsonify({
            "text_analysis": features,
            "interpretation": {
                "high_risk": features['risk_score'] > 50,
                "high_credibility": features['credibility_score'] > 50,
                "overall_assessment": "High credibility" if features['credibility_score'] > features['risk_score'] else "Caution advised"
            }
        })
    except Exception as e:
        return jsonify({"error": "Analysis failed", "details": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)