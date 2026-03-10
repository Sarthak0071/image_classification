import requests

try:
    response = requests.get('http://127.0.0.1:8000/')
    print("Status:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print("Error:", type(e).__name__, str(e))