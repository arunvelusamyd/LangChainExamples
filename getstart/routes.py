from flask import Blueprint, request, jsonify
from rag_engine import rag_engine

rag_bp = Blueprint("rag", __name__, url_prefix="/api")


@rag_bp.route("/rag", methods=["POST"])
def rag_query():
    """
    Accepts a JSON payload with a prompt and returns the RAG answer.

    Request JSON:
    {
        "prompt": "Your question here"
    }

    Response JSON:
    {
        "question": "Your question here",
        "answer": "Generated answer",
        "sources": ["source chunk 1", "source chunk 2", ...]
    }
    """
    try:
        data = request.get_json()

        if not data or "prompt" not in data:
            return jsonify({"error": "Missing 'prompt' field in request body"}), 400

        question = data["prompt"].strip()

        if not question:
            return jsonify({"error": "'prompt' cannot be empty"}), 400

        # Query RAG engine
        result = rag_engine.query(question)

        return jsonify(result), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@rag_bp.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy"}), 200

