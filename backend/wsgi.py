"""Gunicorn entry point: gunicorn -w 1 -b 0.0.0.0:$PORT wsgi:app"""
from app import create_app

app = create_app()
