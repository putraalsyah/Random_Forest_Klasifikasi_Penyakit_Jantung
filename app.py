"""
TA-06: Flask Web Application for Heart Disease Prediction
Backend API using Random Forest Model
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model dan scaler
MODEL_PATH = 'best_random_forest_model.pkl'
SCALER_PATH = 'scaler.pkl'

# Global variables untuk model dan scaler
model = None
scaler = None

def load_model_and_scaler():
    """Load model dan scaler saat aplikasi start"""
    global model, scaler
    
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("✓ Model berhasil dimuat!")
        
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Scaler berhasil dimuat!")
        
        return True
    except FileNotFoundError as e:
        print(f"✗ Error: File tidak ditemukan - {e}")
        print("  Pastikan file 'best_random_forest_model.pkl' dan 'scaler.pkl' ada di direktori ini")
        return False
    except Exception as e:
        print(f"✗ Error saat memuat model: {e}")
        return False

# Load model saat aplikasi start
load_model_and_scaler()

# Feature names sesuai dengan dataset Heart Disease
FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 
    'fbs', 'restecg', 'thalach', 'exang', 
    'oldpeak', 'slope', 'ca', 'thal'
]

# Deskripsi fitur untuk membantu user
FEATURE_INFO = {
    'age': {'label': 'Age', 'type': 'number', 'min': 1, 'max': 120, 'unit': 'years'},
    'sex': {'label': 'Sex', 'type': 'select', 'options': {'1': 'Male', '0': 'Female'}},
    'cp': {'label': 'Chest Pain Type', 'type': 'select', 'options': {
        '0': 'Typical Angina',
        '1': 'Atypical Angina', 
        '2': 'Non-anginal Pain',
        '3': 'Asymptomatic'
    }},
    'trestbps': {'label': 'Resting Blood Pressure', 'type': 'number', 'min': 80, 'max': 200, 'unit': 'mm Hg'},
    'chol': {'label': 'Serum Cholesterol', 'type': 'number', 'min': 100, 'max': 600, 'unit': 'mg/dl'},
    'fbs': {'label': 'Fasting Blood Sugar > 120 mg/dl', 'type': 'select', 'options': {'1': 'True', '0': 'False'}},
    'restecg': {'label': 'Resting ECG Results', 'type': 'select', 'options': {
        '0': 'Normal',
        '1': 'ST-T Wave Abnormality',
        '2': 'Left Ventricular Hypertrophy'
    }},
    'thalach': {'label': 'Maximum Heart Rate Achieved', 'type': 'number', 'min': 60, 'max': 220, 'unit': 'bpm'},
    'exang': {'label': 'Exercise Induced Angina', 'type': 'select', 'options': {'1': 'Yes', '0': 'No'}},
    'oldpeak': {'label': 'ST Depression Induced by Exercise', 'type': 'number', 'min': 0, 'max': 7, 'step': 0.1, 'unit': 'depression'},
    'slope': {'label': 'Slope of Peak Exercise ST Segment', 'type': 'select', 'options': {
        '0': 'Upsloping',
        '1': 'Flat',
        '2': 'Downsloping'
    }},
    'ca': {'label': 'Number of Major Vessels (0-3)', 'type': 'number', 'min': 0, 'max': 3, 'unit': 'vessels'},
    'thal': {'label': 'Thalassemia', 'type': 'select', 'options': {
        '0': 'Normal',
        '1': 'Fixed Defect',
        '2': 'Reversible Defect',
        '3': 'Not Described'
    }}
}

@app.route('/')
def home():
    """Homepage dengan form input"""
    return render_template('index.html', feature_info=FEATURE_INFO)

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint untuk prediksi"""
    
    if model is None or scaler is None:
        return jsonify({
            'success': False,
            'error': 'Model atau scaler belum dimuat. Silakan restart aplikasi.'
        }), 500
    
    try:
        # Ambil data dari form
        data = request.get_json()
        
        # Validasi input
        if not data:
            return jsonify({
                'success': False,
                'error': 'Data tidak valid. Pastikan semua field diisi.'
            }), 400
        
        # Ekstrak fitur sesuai urutan
        features = []
        missing_features = []
        
        for feature_name in FEATURE_NAMES:
            value = data.get(feature_name)
            if value is None or value == '':
                missing_features.append(feature_name)
            else:
                try:
                    features.append(float(value))
                except ValueError:
                    return jsonify({
                        'success': False,
                        'error': f'Nilai tidak valid untuk {feature_name}'
                    }), 400
        
        if missing_features:
            return jsonify({
                'success': False,
                'error': f'Field berikut harus diisi: {", ".join(missing_features)}'
            }), 400
        
        # Konversi ke numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Buat DataFrame dengan nama kolom yang sesuai
        features_df = pd.DataFrame(features_array, columns=FEATURE_NAMES)
        
        # Scaling
        features_scaled = scaler.transform(features_df)
        
        # Prediksi
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Confidence score
        confidence = float(max(prediction_proba)) * 100
        
        # Hasil prediksi
        result = {
            'success': True,
            'prediction': int(prediction),
            'prediction_label': 'Heart Disease Detected' if prediction == 1 else 'No Heart Disease',
            'confidence': round(confidence, 2),
            'probability_no_disease': round(float(prediction_proba[0]) * 100, 2),
            'probability_disease': round(float(prediction_proba[1]) * 100, 2),
            'risk_level': get_risk_level(prediction, confidence),
            'recommendation': get_recommendation(prediction, confidence)
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan saat melakukan prediksi: {str(e)}'
        }), 500

def get_risk_level(prediction, confidence):
    """Menentukan level risiko berdasarkan prediksi dan confidence"""
    if prediction == 0:
        if confidence >= 80:
            return 'Low Risk'
        elif confidence >= 60:
            return 'Low-Medium Risk'
        else:
            return 'Medium Risk'
    else:
        if confidence >= 80:
            return 'High Risk'
        elif confidence >= 60:
            return 'Medium-High Risk'
        else:
            return 'Medium Risk'

def get_recommendation(prediction, confidence):
    """Memberikan rekomendasi berdasarkan hasil prediksi"""
    if prediction == 0:
        if confidence >= 80:
            return "Hasil menunjukkan risiko rendah penyakit jantung. Tetap jaga pola hidup sehat dengan olahraga teratur dan diet seimbang."
        else:
            return "Meskipun risiko rendah, sebaiknya tetap rutin check-up dan konsultasi dengan dokter untuk pencegahan."
    else:
        if confidence >= 80:
            return "⚠️ PERHATIAN: Hasil menunjukkan risiko tinggi penyakit jantung. Segera konsultasi dengan dokter spesialis jantung untuk pemeriksaan lebih lanjut!"
        else:
            return "Hasil menunjukkan potensi risiko penyakit jantung. Sangat disarankan untuk berkonsultasi dengan dokter untuk pemeriksaan lebih detail."

@app.route('/about')
def about():
    """Halaman informasi tentang aplikasi"""
    return jsonify({
        'app_name': 'Heart Disease Prediction System',
        'version': '1.0.0',
        'model': 'Random Forest Classifier',
        'dataset': 'Heart Disease UCI Dataset',
        'features': len(FEATURE_NAMES),
        'author': 'TA-06 Project'
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    model_loaded = model is not None
    scaler_loaded = scaler is not None
    
    return jsonify({
        'status': 'healthy' if (model_loaded and scaler_loaded) else 'unhealthy',
        'model_loaded': model_loaded,
        'scaler_loaded': scaler_loaded
    })

# Error handlers
@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint tidak ditemukan'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🏥 HEART DISEASE PREDICTION WEB APPLICATION")
    print("=" * 60)
    print("Model: Random Forest Classifier")
    print("Dataset: Heart Disease UCI")
    print("=" * 60)
    
    if model is None or scaler is None:
        print("\n⚠️  WARNING: Model atau scaler gagal dimuat!")
        print("   Pastikan file berikut ada di direktori ini:")
        print("   - best_random_forest_model.pkl")
        print("   - scaler.pkl")
        print("\n   Jalankan notebook TA-06 terlebih dahulu untuk generate model.\n")
    else:
        print("\n✓ Model dan scaler berhasil dimuat!")
        print("✓ Aplikasi siap digunakan!\n")
    
    print("=" * 60)
    print("🌐 Aplikasi berjalan di: http://127.0.0.1:5000")
    print("=" * 60)
    print("\nTekan CTRL+C untuk menghentikan server\n")
    
    # Jalankan aplikasi
    app.run(debug=True, host='0.0.0.0', port=5000)