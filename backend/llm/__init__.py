"""The LLM library: the LangGraph agent, the Gemini adapter, prompts and tools.

It has no process, port or database. The service that runs it passes its data in
through ``backend.llm.ports``. Import submodules directly (``backend.llm.runner``):
this package imports nothing on its own, so importing a small part of it, such as
``backend.llm.embeddings``, never loads the agent.
"""
