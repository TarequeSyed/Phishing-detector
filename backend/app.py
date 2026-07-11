import os
from flask import Flask
from models.scan import Scan
from database import db
from flask_cors import CORS
from dotenv import load_dotenv

# Load the environment variables from your .env file
load_dotenv()

def create_app():
    app = Flask(__name__)

    
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is missing! Check your .env file.")

    app.config["SQLALCHEMY_DATABASE_URI"] = database_url
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    db.init_app(app)
    CORS(app)

    # Blueprint registration 
    from routes.analyze import analyze_bp
    app.register_blueprint(analyze_bp)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)