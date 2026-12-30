#!/bin/bash
# A copy of Ollama 0.30.8 whose requests do not ask llama-server for prompt caching: the JSON key "cache_prompt" is renamed in the copied
# binary (same length), so llama-server falls back to its default, which LLAMA_ARG_CACHE_PROMPT=0 switches off. Then a three-prompt check.
V=~/vulcan; N=$V/ollama-0.30.8-nocache
if [ ! -d $N ]; then cp -r $V/ollama-0.30.8 $N.tmp; python3 - $N.tmp/bin/ollama <<'P'
import sys,re; p=sys.argv[1]; b=open(p,'rb').read(); k=[m.start() for m in re.finditer(rb'json:"cache_prompt',b)]; print('json tags',len(k),[b[i:i+40] for i in k][:4])
assert len(k)==1; b=b.replace(b'json:"cache_prompt',b'json:"xache_prompt'); open(p,'wb').write(b)
P
[ $? = 0 ] && mv $N.tmp $N || exit 1; fi
( LLAMA_ARG_CACHE_PROMPT=0 LLAMA_ARG_CACHE_RAM=0 CUDA_VISIBLE_DEVICES=0,1,2,3 OLLAMA_HOST=127.0.0.1:11451 OLLAMA_MODELS=$V/ollama_models OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 OLLAMA_SCHED_SPREAD=1 OLLAMA_KEEP_ALIVE=-1 setsid nohup $N/bin/ollama serve > /tmp/probe_nc2.log 2>&1 < /dev/null & )
for _ in $(seq 60); do curl -sf http://127.0.0.1:11451/api/version && break; sleep 1; done; echo
P=$(python3 -c "print('You are a careful assistant. '*60)")
for q in "$P Say one." "$P Say two." "$P Say one."; do curl -s --max-time 900 http://127.0.0.1:11451/api/generate -d "$(python3 -c 'import json,sys;print(json.dumps(dict(model="qwen2.5-coder:32b",prompt=sys.argv[1],stream=False,options=dict(temperature=0,num_predict=8))))' "$q")" | cut -c1-140; echo; done
grep -o "cached n_tokens = [0-9]*\|task.n_tokens = [0-9]*" /tmp/probe_nc2.log | tr '\n' ' '; pkill -f "[o]llama-0.30.8-nocache"; echo; echo done
