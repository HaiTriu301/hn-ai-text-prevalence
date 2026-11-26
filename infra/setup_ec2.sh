#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu EC2 instance:
# Docker + Compose plugin, AWS CLI, Python venv with the project requirements.
# Usage:  bash infra/setup_ec2.sh
set -euo pipefail

sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git unzip python3-venv

# Docker (official convenience script) + run docker without sudo
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"

# AWS CLI v2
curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
unzip -q -o /tmp/awscliv2.zip -d /tmp && sudo /tmp/aws/install --update

# Python environment for scripts run outside containers (download, EDA, analysis)
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-spark.txt

echo "Done. Log out and back in so the docker group applies, then: cd infra && docker compose up -d --build --scale spark-worker=3"
