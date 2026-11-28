# Collection image: headless chromium, tcpdump and tor in one network namespace,
# so a capture on eth0 contains the agent's traffic and nothing else.
FROM mcr.microsoft.com/playwright/python:v1.49.1-jammy

RUN apt-get update \
    && apt-get install -y --no-install-recommends tcpdump tor ethtool \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /work
ENV PYTHONUNBUFFERED=1
