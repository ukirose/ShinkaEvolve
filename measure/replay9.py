"""Replay the clustering numbers. From the repository root: uv run python replay.py [seeds per kind of data set]"""
import hashlib, itertools, json, logging, os, resource, sqlite3, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
# No .env file, price download, proxy or real key: only 127.0.0.1 is contacted. One BLAS thread keeps CPU times comparable.
os.environ.update(SHINKA_SKIP_DOTENV="1", SHINKA_PRICING_MODE="offline", NO_PROXY="127.0.0.1", OPENAI_API_KEY="unused")
os.environ.update(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1"))
import numpy as np
from sklearn.mixture import GaussianMixture
from shinka.core import EvolutionConfig, ShinkaEvolveRunner
from shinka.database import DatabaseConfig
from shinka.embed import EmbeddingClient
from shinka.launch import LocalJobConfig

cluster = EmbeddingClient("text-embedding-3-small").get_embedding_clusters
unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
peak_mb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
moved = lambda x: int((GaussianMixture(4, random_state=42).fit(x).predict(x) != cluster(x)).sum())

def lineages(n, similarity, seed, d=1536):  # up to 11 groups around one common direction
    rng = np.random.default_rng([n, int(similarity * 100), seed])
    common, k = rng.standard_normal(d), int(rng.integers(1, 12))
    group, noise = rng.standard_normal((k, d))[rng.integers(k, size=n)], rng.standard_normal((n, d))
    return unit(similarity**0.5 * common + (1 - similarity) ** 0.5 * (0.6**0.5 * group + 0.4**0.5 * noise)).tolist()

def small_edits(seed, d=768):  # every program is a tiny edit of an earlier one
    rng = np.random.default_rng(seed)
    n, groups, step = int(rng.integers(150, 500)), int(rng.integers(1, 4)), 10 ** rng.uniform(-2.5, -1.6)
    points = list(unit(rng.standard_normal((groups, d))))
    for _ in range(n - groups):
        points.append(points[rng.integers(len(points))] + step * rng.standard_normal(d) / d**0.5)
    return unit(np.array(points)).tolist()

PROGRAM = "# EVOLVE-BLOCK-START\nx = %d\n# EVOLVE-BLOCK-END\n"
EVALUATE = """import json, sys
for name, data in ("metrics", {"combined_score": 1.0}), ("correct", {"correct": True, "error": None}):
    json.dump(data, open(f"{sys.argv[sys.argv.index('--results_dir') + 1]}/{name}.json", "w"))"""
class Fake(BaseHTTPRequestHandler):  # chat: the program with a new constant; embeddings: similarity about 0.8
    count, log_message = itertools.count(1), lambda *_: None
    def do_POST(self):
        seed = list(hashlib.sha256(self.rfile.read(int(self.headers["Content-Length"]))).digest())
        vector = np.random.default_rng(1).standard_normal(1536) + np.random.default_rng(seed).standard_normal((1, 1536)) / 2
        text = f"<NAME>\nx\n</NAME>\n<DESCRIPTION>\nx\n</DESCRIPTION>\n<CODE>\n```python\n{PROGRAM % next(self.count)}```\n</CODE>"
        reply = {"id": "1", "created": 0, "model": "fake", "data": [{"index": 0, "embedding": unit(vector)[0].tolist()}],
                 "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                 "usage": dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"), 1)}
        self.send_response(200), self.end_headers(), self.wfile.write(json.dumps(reply).encode())

if sys.argv[1:2] == ["call"]:
    x = lineages(int(sys.argv[2]), 0.8, 0)
    memory, cpu = peak_mb(), time.process_time()
    cluster(x)
    print(f"1. {len(x)} programs: CPU {time.process_time() - cpu:.2f} s, extra peak memory {peak_mb() - memory:.0f} MB")
elif sys.argv[1:2] == ["evolve"]:
    logging.disable(logging.WARNING)
    url, out = f"local/fake@http://127.0.0.1:{sys.argv[2]}/v1", tempfile.mkdtemp()
    open(f"{out}/initial.py", "w").write(PROGRAM % 0), open(f"{out}/evaluate.py", "w").write(EVALUATE)
    evo = EvolutionConfig(num_generations=200, patch_types=["full"], patch_type_probs=[1.0], llm_models=[url],
                          embedding_model=url, init_program_path=f"{out}/initial.py", results_dir=f"{out}/run")
    ShinkaEvolveRunner(evo, LocalJobConfig(eval_program_path=f"{out}/evaluate.py"), DatabaseConfig(), verbose=False,
                       max_evaluation_jobs=4, max_proposal_jobs=4, max_db_workers=2).run()
    rows = sqlite3.connect(f"{out}/run/programs.sqlite").execute("select count(embedding_cluster_id) from programs").fetchone()[0]
    print(f"2. runner: CPU {time.process_time():.1f} s, peak memory {peak_mb():.0f} MB, {rows} programs clustered")
else:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for step in (["call", "50"], ["call", "200"], ["call", "500"], ["evolve", str(server.server_port)]):  # fresh processes
        run = subprocess.run([sys.executable, __file__, *step], check=True, stdout=subprocess.PIPE, text=True)
        print(run.stdout.splitlines()[-1], flush=True)  # without the runner's tables
    kinds = itertools.product((5, 12, 30, 80, 200), (0.15, 0.5, 0.8, 0.95), range(int((sys.argv + ["1"])[1])))
    sets = [moved(lineages(*kind)) for kind in kinds]
    print(f"3. same labels as a mixture fitted on the raw vectors: {sets.count(0)} of {len(sets)} data sets", flush=True)
    hard = [moved(small_edits(seed)) for seed in (20242, 20456, 20487, 20590, 20689, 20729, 20800)]  # found by a search
    print(f"4. seven hard cases with 768 dimensions, programs that moved: {hard}")
