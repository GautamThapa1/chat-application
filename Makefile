.PHONY: proto back service auth records rag test evals

proto:
	uv run python -m grpc_tools.protoc -I backend/proto \
	  --python_out=backend/generated \
	  --grpc_python_out=backend/generated \
	  backend/proto/chat.proto backend/proto/auth.proto backend/proto/records.proto \
	  backend/proto/rag.proto
	sed -i 's/^import chat_pb2/from backend.generated import chat_pb2/' \
	  backend/generated/chat_pb2_grpc.py
	sed -i 's/^import auth_pb2/from backend.generated import auth_pb2/' \
	  backend/generated/auth_pb2_grpc.py
	sed -i 's/^import records_pb2/from backend.generated import records_pb2/' \
	  backend/generated/records_pb2_grpc.py
	sed -i 's/^import rag_pb2/from backend.generated import rag_pb2/' \
	  backend/generated/rag_pb2_grpc.py

back:
	uv run uvicorn backend.orchestrator.main:app --reload

service:
	uv run python -m backend.chat.main

auth:
	uv run python -m backend.auth.main

records:
	uv run python -m backend.records.main

rag:
	uv run python -m backend.rag.main

test:
	uv run pytest -n auto

# Recorded Gemini answers against the real code: no key, no network.
evals:
	uv run python scripts/offline_evals.py run
