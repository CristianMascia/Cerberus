# Test di Cerberus

Due livelli di verifica:

## `unit/` — test unitari
Verificano i componenti di Cerberus **in isolamento**, senza rete, GPU, SLURM,
Singularity né dipendenze pesanti (solo `unittest` della standard library).

```bash
python -m unittest discover -s test/unit -v
```

Coprono: parsing/validazione di `models.conf` (`cerberus.config`), bin-packing del
posizionamento (`cerberus.placement`), separazione del reasoning e risoluzione
della mappa endpoint (`cerberus.client`), espansione dei GGUF spezzati
(`cerberus.download`), batch API: parsing, split, ripresa e merge (`cerberus.batch`),
backend vLLM: config, stima delle GPU, riga del piano, health e client (`test_vllm.py`),
repliche: config, posizionamento, endpoint e round-robin (`test_replicas.py`),
vLLM nativo senza container: runtime e lancio con un `vllm` finto (`test_vllm_native.py`),
server che muore all'avvio: uscita immediata con nodo, GPU e riga di errore (`test_startup_crash.py`),
batch run con un server che non parte: errore entro pochi secondi, exit 1, teardown, `startup_timeout` e log in `logs/` (`test_batch_startup.py`, con `srun` e `vllm` finti),
abbreviazioni dei comandi: alias fissi, prefissi univoci, prefissi ambigui (`test_cli_abbrev.py`).

## `demo/` — test d'integrazione
Demo eseguibili end-to-end che usano il tool completo (allocazione, avvio dei
server, interrogazione via client):

- `ibisco/` — singolo nodo (un modello grande auto-split su 2 GPU + un piccolo);
- `ibisco_multinode/` — due nodi (due modelli grandi auto-distribuiti);
- `unina_h100/` — sibisco, un nodo 2x H100 (il 70B su una sola GPU);
- `unina_h100_vllm/` — sibisco, vLLM e llama.cpp insieme; `replicas.conf` per le repliche;
- `batch_local/` — batch API in locale, senza SLURM (`run_demo.sh`), con
  `demo/batch_check.py` che verifica i risultati.

Il client condiviso è `demo/demo_client.py` (usato dalle demo IBiSCo e sibisco).
