"""Backend entry point. Run from the backend directory: python app.py"""
from app import create_app
from app.config.settings import load_settings

settings = load_settings()
app = create_app(settings)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=settings.port, debug=settings.flask_env == "development")
