# Use official Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /code

# Copy dependency file
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code
COPY app/ /code/app

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit app
CMD ["streamlit", "run", "/code/app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]