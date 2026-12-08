"""Entry point of the SageMaker Processing job that fits B+G and B+G+J (scikit-learn container): installs the pinned
packages, then runs train_entry.py on the sample written by the Spark job. Metrics go to /opt/ml/processing/output.

    fit_processing.py <plan sha256>
"""
import os
import subprocess
import sys

SRC = "/opt/ml/processing/input/src"
env = dict(os.environ, PYTHONPATH=SRC, SM_CHANNEL_SAMPLE="/opt/ml/processing/input/sample",
           SM_MODEL_DIR="/opt/ml/processing/output")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{SRC}/requirements.txt"], check=True)
subprocess.run([sys.executable, f"{SRC}/train_entry.py", "--plan-sha256", sys.argv[1]], env=env, check=True)
