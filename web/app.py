from flask import Flask, request, render_template
import pickle
import numpy as np # Importé en haut, c'est plus propre

app = Flask(__name__)
# Chargement du modèle
model = pickle.load(open('modelRL.pkl', 'rb')) 

@app.route('/')
def home(): 
    return render_template('index.html')

@app.route('/predict', methods=['POST']) 
def predict(): 
    # On récupère les valeurs. Note : Assure-toi que l'ordre dans le HTML 
    # correspond exactement à l'ordre des colonnes lors de l'entraînement.
    features = [float(x) for x in request.form.values()] 
    
    features_finals = [np.array(features)] 
    prediction = model.predict(features_finals) 
    
    output = round(prediction[0], 2) 

    # CORRECTION ICI : Ajout du 'f' avant les guillemets
    return render_template('index.html', prediction_text=f"La charge d'assurance est de {output} $")

if __name__ == "__main__":
    app.run(debug=True)