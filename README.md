# Cerberus

Serving dichiarativo di modelli LLM su cluster SLURM (IBiSCo, sibisco). In un
solo `models.conf` (TOML) dichiari quali modelli servire e quanto contesto
serve. Cerberus calcola le GPU necessarie, posiziona i modelli su nodi e GPU
dell'allocazione e avvia i server: `llama-server` per i GGUF, `vllm serve` per i
safetensors. Infine scrive `endpoints.json`, che il client usa per instradare le
richieste per **label**.

## Uso

```bash
cerberus validate -c models.conf     # schema + stima GPU/nodi
cerberus download -c models.conf     # pesi nella cache HF (dal login node)
salloc ...                           # l'allocazione la crei tu
cerberus up -c models.conf           # avvia i server, scrive endpoints.json, resta in servizio
cerberus status                      # UP/DOWN di ogni server
cerberus batch submit|run|status|monitor|merge ...   # batch API, vedi docs/batch.md
```

I comandi si possono abbreviare. A ogni livello basta un prefisso univoco
(`cerberus bat mon` è `cerberus batch monitor`); se il prefisso vale per più
comandi Cerberus si ferma ed elenca le possibilità, senza mai tirare a indovinare
(`cerberus d` può essere `down` o `download`). Ci sono poi alias fissi, che restano
validi anche se un comando nuovo rende ambiguo un prefisso, e conviene usarli
negli script:

| Comando | Alias | | Comando `batch` | Alias |
|---|---|---|---|---|
| `batch` | `b` | | `validate` | `v` |
| `download` | `dl` | | `submit` | `sub` |
| `validate` | `v` | | `run` | `r` |
| `status` | `st` | | `status` | `s` |
| | | | `monitor` | `m` |
| | | | `merge` | `mg` |

Quindi `cerberus b m` è `cerberus batch monitor` e `cerberus b s --batch-dir D` è
`cerberus batch status --batch-dir D`. Si abbreviano solo i nomi dei comandi, mai
gli argomenti (una cartella che si chiama `m` resta `m`).

```python
from cerberus import CerberusClient
c = CerberusClient()                                   # legge ./endpoints.json
r = c.chat("qwen3-8b", [{"role": "user", "content": "Ciao"}], reasoning=False)
print(r.content, r.reasoning)
rs = c.chat_batch("qwen3-8b", [msgs1, msgs2, ...])     # richieste in parallelo
```

`models.conf.example` è l'esempio annotato con tutti i campi. I principali sono:

- `backend = "llamacpp"` (GGUF, `gguf_file`) oppure `"vllm"` (safetensors di
  `hf_repo`). Un modello vLLM occupa GPU intere.
- `alloc_mode = "AUTO"` (GPU calcolate dai pesi e dal contesto) oppure `"MANUAL"`
  con `num_gpus`.
- `max_input_tokens` + `max_output_tokens` è il contesto di una richiesta;
  `parallel` è il numero di richieste servite insieme.
- `replicas = N` crea N server identici, ognuno sulla sua GPU; il client alterna
  le richieste tra le copie.

Su sibisco l'ambiente è in `profiles/unina-h100.env` (immagini `.sif`,
`HF_HOME`, token). Per lanciare vLLM senza container basta mettere nel modello
(o in `[defaults]`) `vllm_env = "~/miniforge3/envs/vllm-base"`, l'env con vllm
installato: vince sulla `.sif` e vale anche per gli shard della batch API. Senza
`vllm_env` si usa `CERBERUS_VLLM_ENV` se esportata, altrimenti la `.sif`. Il tensor parallel di vLLM su 2 GPU lì non funziona (P2P tra
le GPU rotto), mentre le repliche sì.
Opzioni in più per `vllm serve` vanno in `vllm_args` (nel modello o in
`[defaults]`, solo con `backend = "vllm"`), una lista di stringhe aggiunte in coda
così come sono, per esempio `vllm_args = ["--safetensors-load-strategy", "eager"]`.

`startup_timeout` (secondi, nel modello o in `[defaults]`) è quanto aspettare che
i server diventino sani; senza, 600 s per llama.cpp e 1500 s per vLLM
(`CERBERUS_HEALTH_TIMEOUT`, `CERBERUS_HEALTH_TIMEOUT_VLLM`). Se un server muore o
il suo step srun finisce prima di essere pronto, `up` e `batch run` si fermano
subito con exit code e coda del log, fermano gli step ed escono con codice 1
(il task SLURM risulta FAILED). Nella batch API i log dei server di ogni task
stanno in `<batch_dir>/logs/shard_<i>_<jobid>/`, accanto a `shard_<i>_<jobid>.out`.

Sui nodi di calcolo `node_launch.sh` alza il limite soft dei processi/thread
utente (`ulimit -u`) prima di avviare i server, sia per `up` sia per la batch API:
su sibisco il soft è 100 e due repliche vLLM con Apptainer lo superano
("pthread_create failed: Resource temporarily unavailable"). `CERBERUS_NPROC`
sceglie il valore: `max` (default, fino al limite hard), un numero (mai oltre
l'hard, mai più basso di quello attuale) oppure `off`. Il valore scelto finisce
nel log `node_<i>_srun.log`.
Lo stesso valore è il primo comando di `job.sbatch`, insieme a `ulimit -v`, `-m` e
`-s` portati al limite hard (anche in `node_launch.sh`): su sibisco il login ha
`ulimit -v` di 1 GB, che SLURM copia nel job; meglio ancora `[batch] propagate =
"NONE"` o `CERBERUS_PROPAGATE=NONE` (già nel profilo), vedi `docs/batch.md`. Apptainer (Go) parte con
`GOMAXPROCS=4` (`CERBERUS_GOMAXPROCS`, `off` per non toccarlo): altrimenti apre un
thread per ogni CPU del nodo (256 su sibisco) per ogni server.

## Altri strumenti

- `scripts/bench.py`: benchmark di un modello servito (`run`) e confronto tra
  risultati (`compare`); configurazioni e job in `test/bench/`.
- `scripts/new-exp.sh`: crea un esperimento vLLM offline (venv sopra l'env
  `vllm-base`, cartella in `~/experiments/`).

## Struttura

| Percorso | Contenuto |
| --- | --- |
| `cerberus/` | config, stima VRAM (`estimator`, `vram`, `vllm_backend`), `placement`, `download`, `deploy` + `node_launch.sh`, `client`, `batch`, `monitor`, `cli` |
| `profiles/` | variabili d'ambiente per cluster |
| `scripts/` | `bench.py`, `new-exp.sh` |
| `test/unit/` | test unitari (niente rete, GPU o SLURM) |
| `test/demo/` | demo d'integrazione: IBiSCo 1 e 2 nodi, sibisco llama.cpp e vLLM, batch in locale |
| `test/bench/` | configurazioni e job del benchmark |
| `docs/batch.md` | formato dell'input e comandi della batch API |

## Test

```bash
pip install -e .
python -m unittest discover -s test/unit
```
