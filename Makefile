.PHONY: install playground run server generate-traces grade

install:
	agents-cli install

playground:
	agents-cli playground

server:
	uv run python -m expense_agent.server ${ARGS}

run:
	agents-cli run "$(filter-out $@,$(MAKECMDGOALS))"

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	agents-cli eval grade

%:
	@:
