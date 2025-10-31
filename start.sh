#!/bin/bash
# Run both servers
uvicorn llm_server:app --host 0.0.0.0 --port 8001 &
streamlit run app.py --server.address 0.0.0.0 --server.port 8501