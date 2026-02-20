from flask import Flask, render_template, request, jsonify, send_file
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import re
import os
from datetime import datetime
from werkzeug.utils import secure_filename
import sys

# Add preprocessing module to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Preprocessing'))

try:
    from preprocessing_sentimen import IndonesianTextNormalizer
    normalizer = IndonesianTextNormalizer()
    USE_NORMALIZER = True
except:
    USE_NORMALIZER = False
    print("Warning: preprocessing_sentimen not found, using basic preprocessing")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure upload folder exists
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Load IndoBERT model
MODEL_PATH = './backend/IndoBERT_Skena2'
print("="*60)
print("Loading IndoBERT Model...")
print(f"Model Path: {MODEL_PATH}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

print(f"Device: {device}")
print("Model loaded successfully!")
print("="*60)

# Sentiment labels (2 classes)
LABEL_MAP = {
    0: 'Positif',
    1: 'Negatif'
}

def preprocess_text(text):
    """Preprocessing teks"""
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    
    if USE_NORMALIZER:
        words = text.split()
        normalized_words = [normalizer.normalization_dict.get(word, word) for word in words]
        text = ' '.join(normalized_words)
    
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def predict_sentiment(text):
    """Prediksi sentimen"""
    if not text or text.strip() == '' or pd.isna(text):
        return {
            'label': 'Negatif', 
            'confidence': 0.0, 
            'all_scores': {'Positif': 0.0, 'Negatif': 0.0}
        }
    
    processed_text = preprocess_text(text)
    
    if not processed_text or processed_text.strip() == '':
        return {
            'label': 'Negatif', 
            'confidence': 0.0, 
            'all_scores': {'Positif': 0.0, 'Negatif': 0.0}
        }
    
    inputs = tokenizer(processed_text, return_tensors='pt', truncation=True, 
                      max_length=512, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_class].item()
    
    all_scores = {LABEL_MAP[i]: float(probabilities[0][i].item()) for i in range(len(LABEL_MAP))}
    
    return {
        'label': LABEL_MAP[predicted_class],
        'confidence': float(confidence),
        'all_scores': all_scores
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'Teks tidak boleh kosong'}), 400
        
        result = predict_sentiment(text)
        result['original_text'] = text
        result['processed_text'] = preprocess_text(text)
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analyze_csv', methods=['POST'])
def analyze_csv():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'File tidak ditemukan'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Tidak ada file yang dipilih'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'File harus berformat CSV'}), 400
        
        df = pd.read_csv(file)
        columns = df.columns.tolist()
        
        return jsonify({
            'columns': columns,
            'row_count': len(df),
            'preview': df.head(5).to_dict('records')
        })
    except Exception as e:
        return jsonify({'error': f'Error membaca file: {str(e)}'}), 500

@app.route('/process_csv', methods=['POST'])
def process_csv():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'File tidak ditemukan'}), 400
        
        file = request.files['file']
        column_name = request.form.get('column')
        
        if not column_name:
            return jsonify({'error': 'Kolom tidak dipilih'}), 400
        
        df = pd.read_csv(file)
        
        if column_name not in df.columns:
            return jsonify({'error': f'Kolom "{column_name}" tidak ditemukan'}), 400
        
        results = []
        for idx, row in df.iterrows():
            text = row[column_name]
            
            # Handle NaN or empty values
            if pd.isna(text) or str(text).strip() == '':
                text = ''
                processed = ''
                sentiment = 'Negatif'
                confidence = '0.00%'
                confidence_raw = 0.0
            else:
                text = str(text)
                prediction = predict_sentiment(text)
                processed = preprocess_text(text)
                sentiment = prediction['label']
                confidence = f"{prediction['confidence']*100:.2f}%"
                confidence_raw = prediction['confidence']
            
            results.append({
                'index': idx + 1,
                'original_text': text,
                'processed_text': processed,
                'sentiment': sentiment,
                'confidence': confidence,
                'confidence_raw': confidence_raw
            })
        
        result_df = pd.DataFrame(results)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        temp_filename = f'hasil_analisis_{timestamp}.csv'
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
        result_df.to_csv(temp_path, index=False, encoding='utf-8-sig')
        
        summary = {
            'total': len(results),
            'positif': sum(1 for r in results if r['sentiment'] == 'Positif'),
            'negatif': sum(1 for r in results if r['sentiment'] == 'Negatif')
        }
        
        return jsonify({
            'results': results[:100],
            'total_results': len(results),
            'download_filename': temp_filename,
            'summary': summary
        })
    except Exception as e:
        return jsonify({'error': f'Error memproses file: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_file(filename):
    try:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': 'File tidak ditemukan'}), 404
        
        return send_file(file_path, as_attachment=True, download_name=filename)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 WEBSITE ANALISIS SENTIMEN INDOBERT")
    print("   Opini Publik - Presiden Prabowo Subianto")
    print("="*60)
    print(f"📍 Server: http://localhost:5000")
    print(f"🤖 Model: IndoBERT_Skena2 (2 Classes: Positif & Negatif)")
    print(f"💻 Device: {device}")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)