# Corrected agent settings (temperature 0)

Both files change third-party software, not Vulcan. Vulcan runs the published agents unchanged unless you apply them.

- `secvuleval_planning_temperature.patch`: SecVulEval (commit d937c24) stores the Planning agent's temperature but does not pass it to the model call, which then samples at its default of 0.1. The patch passes it on. Apply it in a copy of the SecVulEval checkout with `patch -p1 < secvuleval_planning_temperature.patch`, and point `--secvuleval-path` to that copy.
- `ollama_no_prompt_cache.sh`: makes a copy of Ollama 0.30.8 that does not request prompt caching, and checks it with three prompts. Start the copy with `LLAMA_ARG_CACHE_PROMPT=0 LLAMA_ARG_CACHE_RAM=0`.
