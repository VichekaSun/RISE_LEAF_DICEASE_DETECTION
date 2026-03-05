FROM public.ecr.aws/lambda/python:3.11

# Copy requirements first
COPY requirements.txt ${LAMBDA_TASK_ROOT}

# Install dependencies
RUN pip install -r requirements.txt

# Copy application
COPY app.py ${LAMBDA_TASK_ROOT}
COPY model_weights/ /opt/ml/model/

# Set the CMD to your handler
CMD [ "app.lambda_handler" ]