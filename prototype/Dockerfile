# --- Backend Dockerfile ---

# 1. Use an official Python runtime as a parent image
FROM python:3.9-slim

# 2. Set the working directory in the container
WORKDIR /app/prototype

# 3. Copy requirements first to leverage Docker layer caching
COPY backend/requirements.txt /app/prototype/backend/
RUN pip install --no-cache-dir -r /app/prototype/backend/requirements.txt

# 4. Copy the entire application source code
COPY . /app/prototype

# 5. Expose the port the app runs on
EXPOSE 8000

# 6. Define the command to run the application
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]