r"""AutoConfig: objek tervalidasi, field yang ditulis ulang, dan tiga kegagalan yang wajib dikenali.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh jaringan; tidak pernah memakai trust_remote_code.
"""
from transformers import AutoConfig

c = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-135M")
print(type(c).__name__, c.rope_parameters, hasattr(c, "rope_theta"))
g = AutoConfig.from_pretrained("openai-community/gpt2")
print(type(g).__name__, "n_inner =", g.n_inner, "| num_hidden_layers (alias n_layer) =", g.num_hidden_layers)
q = AutoConfig.from_pretrained("Qwen/Qwen4-35B-A3B").text_config
print(type(q).__name__, q.ngram_size, q.seed, q.layer_types[:4])
for repo in ["meta-llama/Llama-3.1-8B", "moonshotai/Kimi-K3", "zai-org/GLM-5.4"]:
    try:
        AutoConfig.from_pretrained(repo)
    except Exception as e:  # noqa: BLE001 — sengaja ditangkap untuk ditunjukkan
        print(repo, type(e).__name__, str(e)[:90].replace("\n", " "))
