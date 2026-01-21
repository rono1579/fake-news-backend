import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_curve, roc_auc_score, roc_curve, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.utils import shuffle
import joblib
# from utils.helpers import text_cleaning
from xgboost import XGBClassifier
import matplotlib
# Set the backend to Agg to avoid Qt issues
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import json
from datetime import datetime
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Load and prepare data
df_fake = pd.read_csv("../dataset/fake.csv")
df_true = pd.read_csv("../dataset/true.csv")

df_fake = df_fake.head(1500)
df_true = df_true.tail(1500)

# Add labels
df_fake['label'] = 1  # 1 for fake
df_true['label'] = 0  # 0 for true

df = pd.concat([df_fake, df_true], axis=0)
df = shuffle(df, random_state=12).reset_index(drop=True)

# Clean data
df = df.dropna()
df = df.drop(["subject", "date"], axis=1, errors='ignore')

def text_cleaning(text):
    #special chars
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    #to lowercase
    text = text.lower()

    #lemmatize => reduce words to their base dictionary form(lemma) i/o -> valid words
    lemmatizer = WordNetLemmatizer()
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words
             if word not in stopwords.words('english')]
    
    return ' '.join(words)

df['text'] = df['text'].apply(text_cleaning)

# Use more data if available, or sample properly
if len(df) > 3000:
    df = df.sample(3000, random_state=42)

print(f"Dataset shape: {df.shape}")
print(f"Label distribution:\n{df['label'].value_counts()}")

# Split data - Keep raw text for pipeline
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df['label']
)

# Create the complete preprocessing and modeling pipeline
def create_complete_pipeline():
    """Create a complete pipeline that takes raw text and outputs predictions"""
    
    # Text feature extraction
    features = FeatureUnion([
        ('tfidf', TfidfVectorizer(
            stop_words="english", 
            max_df=0.7, 
            min_df=5, 
            ngram_range=(1, 2), 
            max_features=5000
        )),
        ('count', CountVectorizer(
            stop_words='english', 
            ngram_range=(1, 2), 
            max_features=3000
        ))
    ])
    
    # Dimensionality reduction
    svd = TruncatedSVD(n_components=300, random_state=42, algorithm='randomized')
    
    # Base models for stacking
    base_models = [
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
        ('pac', PassiveAggressiveClassifier(max_iter=1000, random_state=42)),
        ('svm', SVC(kernel='linear', probability=True, random_state=42)),
        ('knn', KNeighborsClassifier(n_neighbors=5)),
        ('xgb', XGBClassifier(random_state=42, verbosity=0))
    ]
    
    # Stacking classifier
    stacking_classifier = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(),
        cv=3
    )
    
    # Complete pipeline
    pipeline = ImbPipeline([
        ('features', features),
        ('svd', svd),
        ('smote', SMOTE(random_state=42)),
        ('classifier', stacking_classifier)
    ])
    
    return pipeline

# Create the pipeline
pipeline = create_complete_pipeline()

def evaluation(model, X_train, X_test, y_train, y_test, model_name="Model", plot=False):
    """Comprehensive model evaluation function"""
    # Train predictions - model should expect raw text
    y_pred = model.predict(X_test)
    
    # Check if model has predict_proba
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)
        auc_score = roc_auc_score(y_test, y_pred_proba[:, 1])
    else:
        y_pred_proba = None
        auc_score = "N/A"
    
    # Multiple metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Cross-validation on training data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    
    print(f"\n=== {model_name.upper()} EVALUATION ===")
    print(f"Accuracy: {accuracy:.4f}")
    if auc_score != "N/A":
        print(f"AUC-ROC: {auc_score:.4f}")
    else:
        print(f"AUC-ROC: {auc_score}")
    print(f"Cross-Validation Scores: {cv_scores}")
    print(f"CV Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Plotting (only if we have probability scores and plot is True)
    if plot and y_pred_proba is not None and auc_score != "N/A":
        _plot_evaluation_metrics(y_test, y_pred_proba, cv_scores, model_name)
    
    return {
        'accuracy': accuracy,
        'auc_score': auc_score if auc_score != "N/A" else 0,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm.tolist()
    }

def _plot_evaluation_metrics(y_test, y_pred_proba, cv_scores, model_name):
    """Plot evaluation metrics without display"""
    try:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
        auc_score = roc_auc_score(y_test, y_pred_proba[:, 1])
        
        plt.figure(figsize=(12, 10))
        
        # ROC Curve
        plt.subplot(2, 2, 1)
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})', color='blue', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{model_name} - ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        plt.subplot(2, 2, 2)
        plt.plot(recall, precision, label='Precision-Recall Curve', color='green', linewidth=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'{model_name} - Precision-Recall Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Cross-Validation Scores
        plt.subplot(2, 2, 3)
        plt.bar(range(1, len(cv_scores) + 1), cv_scores, color='orange', alpha=0.7)
        plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', 
                   label=f'Mean: {cv_scores.mean():.4f}')
        plt.xlabel('CV Fold')
        plt.ylabel('Accuracy')
        plt.title(f'{model_name} - Cross-Validation Scores')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Class distribution
        plt.subplot(2, 2, 4)
        unique, counts = np.unique(y_test, return_counts=True)
        plt.bar(unique, counts, color=['green', 'red'], alpha=0.7)
        plt.xlabel('Class (0=True, 1=Fake)')
        plt.ylabel('Count')
        plt.title('Test Set Class Distribution')
        plt.xticks(unique, ['True News', 'Fake News'])
        
        plt.tight_layout()
        # Save plot instead of showing
        plt.savefig(f'{model_name.replace(" ", "_").lower()}_evaluation.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Plot saved as {model_name.replace(' ', '_').lower()}_evaluation.png")
        
    except Exception as e:
        print(f"Could not generate plots: {e}")

def save_model_with_metadata(model, vectorizer, metrics, model_name="fake_news_model"):
    """Save model with comprehensive metadata"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save the complete pipeline (includes vectorizer)
    joblib.dump(model, f"{model_name}_{timestamp}.pkl")
    
    # Save metadata
    metadata = {
        'timestamp': timestamp,
        'metrics': metrics,
        'model_type': 'StackingClassifier',
        'feature_engineering': 'TF-IDF + CountVectorizer + TruncatedSVD',
        'algorithms': ['RandomForest', 'SVM', 'PassiveAggressive', 'KNN', 'XGBoost'],
        'preprocessing': 'Text Cleaning + SMOTE + Dimensionality Reduction'
    }
    
    with open(f"model_metadata_{timestamp}.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Model saved as {model_name}_{timestamp}.pkl")
    print(f"Metadata saved as model_metadata_{timestamp}.json")

def train_individual_models(X_train, y_train, X_test, y_test):
    """Train and evaluate individual models"""
    print("\n" + "="*50)
    print("TRAINING INDIVIDUAL MODELS:")
    
    # Create a separate feature pipeline for individual models
    feature_pipeline = Pipeline([
        ('features', FeatureUnion([
            ('tfidf', TfidfVectorizer(
                stop_words="english", 
                max_df=0.7, 
                min_df=5, 
                ngram_range=(1, 2), 
                max_features=5000
            )),
            ('count', CountVectorizer(
                stop_words='english', 
                ngram_range=(1, 2), 
                max_features=3000
            ))
        ])),
        ('svd', TruncatedSVD(n_components=300, random_state=42))
    ])
    
    # Transform the data once for individual models
    X_train_transformed = feature_pipeline.fit_transform(X_train)
    X_test_transformed = feature_pipeline.transform(X_test)
    
    individual_models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(probability=True, kernel='linear', random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'XGBoost': XGBClassifier(random_state=42, verbosity=0),
        'Passive Aggressive': PassiveAggressiveClassifier(max_iter=1000, random_state=42)
    }
    
    individual_results = {}
    
    for name, model in individual_models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_transformed, y_train)
        individual_results[name] = evaluation(
            model, X_train_transformed, X_test_transformed, y_train, y_test, name, plot=False
        )
    
    return individual_results, feature_pipeline

def main():
    """Main execution function"""
    print("Starting model training with complete pipeline...")
    
    # Train individual models
    individual_results, feature_pipeline = train_individual_models(X_train, y_train, X_test, y_test)
    
    # Train the complete pipeline (takes raw text)
    print("\n" + "="*50)
    print("TRAINING COMPLETE PIPELINE (RAW TEXT INPUT)...")
    
    pipeline.fit(X_train, y_train)
    pipeline_metrics = evaluation(pipeline, X_train, X_test, y_train, y_test, "Complete Pipeline", plot=True)
    
    # Test the pipeline with a sample prediction to ensure it works
    print("\n" + "="*50)
    print("TESTING PIPELINE WITH SAMPLE TEXT...")
    try:
        sample_text = ["This is a sample news article to test the pipeline."]
        prediction = pipeline.predict(sample_text)
        probability = pipeline.predict_proba(sample_text)
        print(f"Sample prediction: {prediction[0]}")
        print(f"Sample probabilities: {probability[0]}")
        print("✓ Pipeline works correctly with raw text input")
    except Exception as e:
        print(f"✗ Pipeline error: {e}")
    
    # Save the best model
    accuracy_threshold = 0.75
    
    # Find best individual model
    best_individual_name = max(individual_results.keys(), key=lambda x: individual_results[x]['accuracy'])
    best_individual_accuracy = individual_results[best_individual_name]['accuracy']
    
    print(f"\nBest individual model: {best_individual_name} with accuracy: {best_individual_accuracy:.4f}")
    print(f"Pipeline accuracy: {pipeline_metrics['accuracy']:.4f}")
    
    # Decide which model to save
    if pipeline_metrics['accuracy'] >= best_individual_accuracy and pipeline_metrics['accuracy'] > accuracy_threshold:
        print("Saving complete pipeline (better performance)...")
        save_model_with_metadata(pipeline, None, pipeline_metrics, "fake_news_pipeline")
        best_model = pipeline
    elif best_individual_accuracy > accuracy_threshold:
        print(f"Saving best individual model: {best_individual_name}...")
        # Create a pipeline for the best individual model
        best_model_pipeline = ImbPipeline([
            ('features', feature_pipeline),
            ('smote', SMOTE(random_state=42)),
            ('classifier', list(individual_results.keys())[list(individual_results.keys()).index(best_individual_name)])
        ])
        best_model_pipeline.fit(X_train, y_train)
        save_model_with_metadata(best_model_pipeline, None, individual_results[best_individual_name], f"fake_news_{best_individual_name.lower()}")
        best_model = best_model_pipeline
    else:
        print(f"No model reached the accuracy threshold of {accuracy_threshold}")
        best_model = None
    
    # Print final comparison
    print("\n" + "="*70)
    print("FINAL MODEL PERFORMANCE SUMMARY:")
    print("="*70)
    print(f"{'Model':<25} {'Accuracy':<10} {'AUC-ROC':<12} {'CV Mean':<10}")
    print("-"*70)
    
    # Combine all results
    all_models = {**individual_results, 'Complete Pipeline': pipeline_metrics}
    
    for model_name, result in all_models.items():
        accuracy = result['accuracy']
        auc = result['auc_score'] if result['auc_score'] != "N/A" else "N/A"
        cv_mean = result['cv_mean']
        
        print(f"{model_name:<25} {accuracy:<10.4f} {str(auc):<12} {cv_mean:<10.4f}")
    
    return best_model

if __name__ == '__main__':
    best_model = main()