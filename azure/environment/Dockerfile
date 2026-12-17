FROM mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04

RUN conda create -y -p /opt/router --override-channels -c conda-forge python=3.12 pip \
    && conda clean -afy

COPY requirements.txt /tmp/requirements.txt
RUN /opt/router/bin/pip install --no-cache-dir -r /tmp/requirements.txt

ENV PATH=/opt/router/bin:$PATH
