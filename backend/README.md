### Run from the repo root

Tested on DGX Spark with Python 3.12 and CUDA PyTorch 2.14.1. Allow about 114 GB of disk space for the BF16 checkpoint.

```sh
python -m pip install -r backend/requirements.txt
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir weights
python backend/serve.py
```

Open http://127.0.0.1:18431. For deployment, edit the systemd and Caddy examples. Set `HOST` and `PROXY_IP` to the server and proxy addresses when using separate machines.

Santa mode adds 2.5 × the paired activation difference after layer 15 (zero-based) at the last 16 prompt positions. No steering during decoding. Run `python backend/derive.py` separately to regenerate the vector in `backend/regenerated.json`.
