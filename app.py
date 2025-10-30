from flask import Flask, request, render_template
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)

# Load the model
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load the CSV file into a DataFrame
file_path = 'C:\\Users\\saiki\\OneDrive\\Desktop\\House_price_estimator\\Formula_approach\\Housing_data.csv'
housing_data = pd.read_csv(file_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    zipcodes = sorted(housing_data['ZIP OR POSTAL CODE'].dropna().unique().astype(int).astype(str))
    property_types = housing_data['PROPERTY TYPE'].dropna().unique().tolist()
    
    return render_template('index.html', zipcodes=zipcodes, property_types=property_types)

@app.route('/estimate', methods=['POST'])
def estimate():
    # Get user inputs
    zipcode = request.form['zipcode']
    beds = int(request.form['beds'])
    baths = float(request.form['baths'])
    sqft = int(request.form['sqft'])
    lot_size = int(request.form['lot_size'])
    year_built = int(request.form['year_built'])
    property_type = request.form['property_type']

    # Prepare input for model prediction
    input_data = np.array([[beds, baths, sqft, lot_size, year_built, 0]])  # 0 for DAYS ON MARKET as it's unknown

    # Make prediction
    estimated_price = model.predict(input_data)[0]

    # Find similar properties
    similar_properties = housing_data[
        (housing_data['ZIP OR POSTAL CODE'] == float(zipcode)) &
        (housing_data['BEDS'].between(beds-1, beds+1)) &
        (housing_data['BATHS'].between(baths-0.5, baths+0.5)) &
        (housing_data['SQUARE FEET'].between(sqft*0.8, sqft*1.2)) &
        (housing_data['PROPERTY TYPE'] == property_type)
    ].sort_values('DAYS ON MARKET').head(5)

    return render_template('result.html', 
                           estimated_price=f"{estimated_price:,.2f}", 
                           model_name=type(model).__name__,
                           user_inputs=request.form, 
                           similar_properties=similar_properties.to_dict('records'))

if __name__ == '__main__':
    app.run(debug=True)