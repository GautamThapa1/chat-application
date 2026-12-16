.PHONY: proto back service auth records test

proto:
	uv run python -m grpc_tools.protoc -I backend/proto \
	  --python_out=backend/generated \
	  --grpc_python_out=backend/generated \
	  backend/proto/chat.proto backend/proto/auth.proto backend/proto/records.proto
	sed -i 's/^import chat_pb2/from backend.generated import chat_pb2/' \
	  backend/generated/chat_pb2_grpc.py
	sed -i 's/^import auth_pb2/from backend.generated import auth_pb2/' \
	  backend/generated/auth_pb2_grpc.py
	sed -i 's/^import records_pb2/from backend.generated import records_pb2/' \
	  backend/generated/records_pb2_grpc.py

back:
	uv run uvicorn backend.orchestrator.main:app --reload

service:
	uv run python -m backend.chat.main

auth:
	uv run python -m backend.auth.main

records:
	uv run python -m backend.records.main

test:
	uv run pytest -n auto