.PHONY: proto back service auth test

proto:
	uv run python -m grpc_tools.protoc -I backend/proto \
	  --python_out=backend/generated \
	  --grpc_python_out=backend/generated \
	  backend/proto/chat.proto backend/proto/auth.proto
	sed -i 's/^import chat_pb2/from backend.generated import chat_pb2/' \
	  backend/generated/chat_pb2_grpc.py
	sed -i 's/^import auth_pb2/from backend.generated import auth_pb2/' \
	  backend/generated/auth_pb2_grpc.py

back:
	uv run uvicorn backend.orchestrator.main:app --reload

service:
	uv run python -m backend.chat.main

auth:
	uv run python -m backend.auth.main

test:
	uv run pytest