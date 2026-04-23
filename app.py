from flask import Flask, request, jsonify
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os
import numpy as np

app = Flask(__name__)
CORS(app)

model = SentenceTransformer('all-mpnet-base-v2')

current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'student_eval_classifier.pkl')

if os.path.exists(model_path):
    classifier = joblib.load(model_path)
    print("SUCCESS: Your Custom MLP Classifier is loaded!")
else:
    print("ERROR: student_eval_classifier.pkl not found!")

@app.route('/evaluate', methods=['POST'])
def evaluate():
    try:
        data = request.json
        ref_ans = data.get('reference_answer', "")
        stu_ans = data.get('student_answer', "")

        embeddings = model.encode([ref_ans, stu_ans])
        ref_vec = embeddings[0].reshape(1, -1)
        stu_vec = embeddings[1].reshape(1, -1)

        semantic_sim = float(cosine_similarity(ref_vec, stu_vec)[0][0])

        probs_raw = classifier.predict_proba(stu_vec)[0]
        probs = [float(p) for p in probs_raw]
        prediction = int(classifier.predict(stu_vec)[0])

        if semantic_sim < 0.35:
            final_score = round(semantic_sim * 100, 2)
            status = "Superficial"
            status_class = "danger"
            feedback = "AI Analysis: No conceptual overlap detected."
            final_probs = [0.9, 0.05, 0.05]
        else:
            final_score = round(max(probs) * 100, 2)
            labels = ["Superficial", "Partial", "Strong"]
            status_classes = ["danger", "warning", "success"]
            status = labels[prediction]
            status_class = status_classes[prediction]
            feedback = f"AI Analysis: This response demonstrates {status.lower()} alignment."
            final_probs = probs

        ref_words = set(ref_ans.lower().split())
        stu_words = stu_ans.split()
        highlights = []
        for word in stu_words:
            clean_word = word.lower().strip('.,!?')
            highlights.append({
                "word": word, 
                "important": clean_word in ref_words and len(clean_word) > 3
            })

        return jsonify({
            "score": final_score,
            "status": status,
            "status_class": status_class,
            "probs": final_probs,
            "highlights": highlights,
            "feedback": feedback
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

# --- ADD THIS BLOCK AT THE BOTTOM ---
if __name__ == '__main__':
    app.run(debug=True, port=5000)
    