from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load the saved model and scaler
with open('random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('standard_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Mapping dictionaries
department_map = {
    'Data Science': 0,
    'Development': 1,
    'Finance': 2,
    'Human Resources': 3,
    'Research & Development': 4,
    'Sales': 5
}

role_map = {
    'Business Analyst': 0,
    'Data Scientist': 1,
    'Delivery Manager': 2,
    'Developer': 3,
    'Finance Manager': 4,
    'Healthcare Representative': 5,
    'Human Resources': 6,
    'Laboratory Technician': 7,
    'Manager': 8,
    'Manager R&D': 9,
    'Manufacturing Director': 10,
    'Research Director': 11,
    'Research Scientist': 12,
    'Sales Executive': 13,
    'Sales Representative': 14,
    'Senior Developer': 15,
    'Senior Manager R&D': 16,
    'Technical Architect': 17,
    'Technical Lead': 18
}

emp_environment_satisfaction_mapping = {
    'Low': 1,
    'Medium': 2,
    'High': 3,
    'Very High': 4
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        emp_department = department_map.get(data['EmpDepartment'])
        emp_role = role_map.get(data['EmpJobRole'])
        env_satisfaction = emp_environment_satisfaction_mapping.get(data['EmpEnvironmentSatisfaction'])

        input_features = np.array([[
            int(data['EmpLastSalaryHikePercent']),
            int(env_satisfaction),
            int(data['YearsSinceLastPromotion']),
            int(data['ExperienceYearsInCurrentRole']),
            int(emp_department),
            int(emp_role),
            int(data['EmpHourlyRate'])
        ]])

        input_scaled = scaler.transform(input_features)

        prediction = model.predict(input_scaled)[0]

        return jsonify({
            'predicted_rating': int(prediction),
            'interpretation': 'Excellent performance' if prediction == 4 else
                              'Good performance' if prediction == 3 else
                              'Needs improvement' if prediction == 2 else
                              'Poor performance'
        })

    except KeyError as e:
        return jsonify({'error': f'Missing input field: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed. {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)
