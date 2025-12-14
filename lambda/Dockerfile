FROM public.ecr.aws/lambda/python:3.11

# Install system dependencies for dlib and opencv
RUN yum install -y \
    gcc-c++ \
    make \
    libX11-devel \
    wget \
    tar \
    gzip \
    && yum clean all

# Install newer CMake (required for dlib >= 3.10.0)
RUN wget https://cmake.org/files/v3.23/cmake-3.23.0-linux-x86_64.sh && \
    sh cmake-3.23.0-linux-x86_64.sh --prefix=/usr/local --skip-license && \
    rm cmake-3.23.0-linux-x86_64.sh

# Update PATH to use newer CMake
ENV PATH="/usr/local/bin:${PATH}"

# Copy requirements
COPY requirements.txt ${LAMBDA_TASK_ROOT}/

# Install Python dependencies
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy function code
COPY compare_faces.py ${LAMBDA_TASK_ROOT}/
COPY upload_image.py ${LAMBDA_TASK_ROOT}/
COPY face_processor.py ${LAMBDA_TASK_ROOT}/

# Copy model files (these are copied to lambda/ dir by build.ps1)
COPY *.caffemodel /opt/
COPY *.prototxt /opt/

CMD ["compare_faces.lambda_handler"]
