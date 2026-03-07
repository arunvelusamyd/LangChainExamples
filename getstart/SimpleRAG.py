from flask import Flask
from routes import rag_bp

app = Flask(__name__)

# Register API blueprint
app.register_blueprint(rag_bp)


@app.route("/", methods=["GET"])
def welcome():
    """Welcome endpoint with API documentation."""
    return {
        "message": "Welcome to RAG API",
        "endpoints": {
            "POST /api/rag": "Submit a prompt and get RAG answer",
            "GET /api/health": "Health check endpoint",
            "GET /": "This welcome message"
        },
        "example_request": {
            "method": "POST",
            "url": "/api/rag",
            "body": {
                "prompt": "When was the James Webb Space Telescope launched?"
            }
        }
    }, 200


if __name__ == "__main__":
    app.run(debug=True, port=8000)


