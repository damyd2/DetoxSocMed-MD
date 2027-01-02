FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir "streamlit>=1.29,<2" pandas plotly \
    && useradd --create-home --uid 1000 dashboard
USER dashboard
WORKDIR /workspace
EXPOSE 8502
CMD ["python", "-m", "streamlit", "run", "research_dashboard.py", "--server.address=0.0.0.0", "--server.port=8502", "--server.headless=true"]
