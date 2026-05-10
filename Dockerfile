# Use the requested PyTorch base image
FROM python:3.13.13

# Set environment variables
# PYTHONDONTWRITEBYTECODE: Prevents Python from writing .pyc files
# PYTHONUNBUFFERED: Ensures logs are sent straight to terminal without buffering
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Set the working directory in the container
WORKDIR /app

# Install system dependencies
# We include git, build-essential, and libgl1 (often needed for OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Create a virtual environment
RUN python3 -m venv /opt/venv
# Make sure the rest of the build uses the virtual environment
ENV PATH="/opt/venv/bin:$PATH"


# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# this is huge so I want to install it before all other requirements
RUN pip install --no-cache-dir spflow==1.1.0

# Copy only the requirements first to leverage Docker cache layers
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your project code
COPY . .

# (Optional) Expose a port for tools like Jupyter, FastAPI, or Flask
EXPOSE 8888

# Default command (can be overridden)
CMD ["python", "main.py"]
