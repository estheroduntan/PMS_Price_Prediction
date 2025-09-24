from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import pandas as pd
from datetime import datetime
from flask import request
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import os
app = Flask(__name__)
app.secret_key = os.urandom(24)

# Flask-Login setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User model
class User(UserMixin):
    def __init__(self, id):
        self.id = id

# Mock user database (replace with real database in production)
users = {
    "admin": {
        "password": generate_password_hash("admin123"),
        "name": "Administrator"
    }
}

@login_manager.user_loader
def load_user(user_id):
    return User(user_id)

# Routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username').strip()
        password = request.form.get('password').strip()
        
        # Debug prints (remove in production)
        print(f"Login attempt - Username: '{username}', Password: '{password}'")
        print(f"Available users: {users.keys()}")
        
        if username.lower() in users:  # Case-insensitive check
            user_data = users[username.lower()]
            if check_password_hash(user_data['password'], password):
                user = User(username)
                login_user(user)
                flash('Logged in successfully!', 'success')
                return redirect(url_for('index'))
        
        flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('login'))

# Load your trained model
model = load_model('price_prediction_model.h5')

# Initialize and fit the scaler
scaler = StandardScaler()
# Mock fitting - in practice you should save/load the scaler from training
df = pd.DataFrame({'Months': np.arange(100)})
scaler.fit(df[['Months']]) 
@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    if request.method == 'POST':
        try:
            forecast_years = int(request.form['years'])
            
            future_months = np.arange(100, 100 + (forecast_years * 12)).reshape(-1, 1)
            future_months_scaled = scaler.transform(future_months)
            future_prices = model.predict(future_months_scaled).flatten()
            
            forecast_dates = pd.date_range(
                start=datetime.now(),
                periods=len(future_months),
                freq='ME'
            )
            
            # Create DataFrame with consistent naming
            forecast_df = pd.DataFrame({
                'Date': forecast_dates,
                'price': future_prices  # Using consistent name here
            })
            
            # Convert dates to strings
            forecast_df['Date'] = forecast_df['Date'].dt.strftime('%d %B, %Y')
            
            # Debug print to verify structure
            print("Forecast data sample:", forecast_df.head())
            print("Dictionary keys:", forecast_df.to_dict('records')[0].keys())
            
            return render_template(
                'index.html',
                forecast=forecast_df.to_dict('records'),
                forecast_years=forecast_years
            )
        except Exception as e:
            return render_template('index.html', error=str(e))
    
    return render_template('index.html', forecast=None)

def load_historical_data():
    df = pd.read_excel('rhoda-dataset-pms.xlsx')
    # Convert Date column to proper datetime and format as string
    df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
    return df.to_dict('records')
@app.route('/historical')
@login_required
def historical():
    data = load_historical_data()
    return render_template('historical.html', historical_data=data)


if __name__ == '__main__':
    app.run(debug=True)