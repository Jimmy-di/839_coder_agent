docker build -f Dockerfile.llm -t llm-gemma .
docker build -f Dockerfile.agent -t coder-agent .

docker network create agent-net || true

docker run -d --rm \
  --name llm \
  --network agent-net \
  -p 8080:8080 \
  llm-gemma

docker run --rm -it \
  --name agent \
  --network agent-net \
  -v /home/z2di/coder/839_coder_agent:/workspace \
  -w /workspace \
  -e WORKSPACE_DIR=/workspace \
  -e LLM_BASE_URL=http://llm:8080/v1 \
  -e LLM_MODEL=gemma \
  coder-agent

