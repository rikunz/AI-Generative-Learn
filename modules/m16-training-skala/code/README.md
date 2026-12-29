# Kode pendamping M16 — Training Skala Besar & Scaling Laws

Semua skrip dijalankan di mesin pembuat kursus pada **25 Desember 2026** (Windows 11, CPU i7-12700H, tanpa GPU;
Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, accelerate 1.16.0; `torch.set_num_threads(4)`). Tidak ada training
sungguhan: yang dijalankan hanya hitungan, inferensi CPU model publik kecil, dan smoke test ≤ 60 detik (CURRICULUM §5).
Waktu di bawah adalah satu mesin dengan beban paralel (beberapa agent bekerja bersamaan); anggap sebagai rentang.

Jalankan dari folder modul `modules/m16-training-skala/`:

```bat
..\..\.work\venv\Scripts\python.exe code\<nama>.py
```

| Skrip | Tingkat | Isi | Waktu |
|---|---|---|---|
| `introspeksi_api.py` | [introspeksi] | signature dan default `fully_shard`, DDP, `checkpoint`, `GradScaler`, `Muon`, `Adafactor`, `init_process_group`, torchrun, `Accelerator`, `TrainingArguments` (nama yang dihapus), `Trainer` | ±15 s |
| `presisi_dtype.py` | [dijalankan] | tabel `torch.finfo`, pembulatan nyata, mengapa master weights fp32 dan loss scaling | < 5 s |
| `hitung_flops.py` | [dijalankan] | FLOPs forward vs forward+backward (`FlopCounterMode`) dibanding 6ND; rantai FLOPs → GPU-jam → biaya | ±10 s |
| `memori_training.py` | [dijalankan] | aktivasi tersimpan vs rumus Korthikanti, gradient checkpointing, byte state optimizer | ±12 s |
| `scaling_law.py` | [dijalankan] | optimum Chinchilla untuk tiga set konstanta, isoFLOP, model nyata | < 1 s |
| `evaluasi_checkpoint.py` | [dijalankan] | inferensi 12 checkpoint Pythia-14m → aset `assets/models/checkpoint-training.js` | ±10 s (dari cache) |
| `konfigurasi_param.py` | [dijalankan] | tangga konfigurasi `project/configs/README.md` dicocokkan dengan `GPT.num_params()` | < 5 s |
| `smoke_train_ddp.py` | [smoke] | `project/llm_mini/train_ddp.py` dengan 2 proses CPU (gloo) lewat torchrun | ±35 s |
| `fsdp2_smoke.py` | [smoke] | `fully_shard` (FSDP2) dengan 2 proses CPU, 5 langkah | ±35 s |

Catatan mesin pembuat: venv kursus membatasi 2 proses `import torch` sekaligus (antrean slot di `sitecustomize`).
torchrun butuh 3 (peluncur + 2 worker) yang saling menunggu, jadi kedua smoke test memberi `AIGEN_SLOT_WAIT=15` ke
proses anaknya supaya proses ketiga lanjut sesudah 15 detik, bukan 150. Di mesin lain variabel itu tidak berpengaruh.

---

## introspeksi_api.py [introspeksi]

```text
torch 2.16.0+cpu

== torch.distributed.fsdp.fully_shard
 (module, *, mesh: 'DeviceMesh | None' = None, reshard_after_forward: 'bool | int | None' = None, shard_placement_fn: 'Callable[[nn.Parameter], ShardPlacementFnResult] | None' = None, mp_policy: 'MixedPrecisionPolicy' = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=None, output_dtype=None, cast_forward_inputs=True, param_dtype_override_fn=None), offload_policy: 'OffloadPolicy' = OffloadPolicy(), ignored_params: 'set[nn.Parameter] | None' = None, dp_mesh_dims: 'DataParallelMeshDims | None' = None)
MixedPrecisionPolicy fields: ['param_dtype', 'reduce_dtype', 'output_dtype', 'cast_forward_inputs', 'param_dtype_override_fn']
FSDPModule metode: ['unshard', 'reshard', 'set_requires_gradient_sync', 'set_reshard_after_backward', 'set_is_last_backward', 'set_modules_to_backward_prefetch']
CPUOffloadPolicy ada: True

== torch.nn.parallel.DistributedDataParallel.__init__
 (self, module, device_ids=None, output_device=None, dim=0, broadcast_buffers=None, init_sync=True, process_group=None, bucket_cap_mb=None, find_unused_parameters=False, check_reduction=False, gradient_as_bucket_view=False, static_graph=False, delay_all_reduce_named_params=None, param_to_hook_all_reduce=None, mixed_precision: torch.nn.parallel.distributed._MixedPrecision | None = None, device_mesh=None, skip_all_reduce_unused_params=False, bucket_cap_mb_list: list[int] | None = None, batched_grad_copy=False, forward_sync_buffers: bool | None = None, lazy_bucket_allocation=False)
DDP metode: ['no_sync', 'join', 'register_comm_hook']
_DEFAULT_BUCKET_CAP_MB = 25
DDP doc 'deprecated':                     buffers of the module at beginning of the ``forward``                           function. (default: ``None``)                            .. deprecated:: 2.13                               Use ``forward_sync_buffers`` instead.         init_sync (bool): Whether 

== torch.utils.checkpoint.checkpoint
 (function=None, *args, use_reentrant: 'bool | None' = None, preserve_rng_state: 'bool' = True, context_fn: 'Callable[[], Tuple[ContextManager, ContextManager]]' = <function noop_context_fn at 0x000002432BA0BCE0>, determinism_check: 'str' = 'default', debug: 'bool' = False, early_stop: 'bool' = True, respect_saved_tensors_hooks: 'bool | None' = None, **kwargs)
peringatan tanpa use_reentrant: ['torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly. In a future release, calling checkpoint without use_reentrant will ra']

== torch.amp.GradScaler.__init__
 (self, device: 'str | None' = None, init_scale: 'float' = 65536.0, growth_factor: 'float' = 2.0, backoff_factor: 'float' = 0.5, growth_interval: 'int' = 2000, enabled: 'bool' = True) -> 'None'
GradScaler() aktif: False | peringatan: ['torch.cuda.amp.GradScaler is enabled, but CUDA is not available.  Disabling.']
GradScaler('cpu') aktif: True | skala awal: 65536.0

== torch.optim.Muon.__init__
 (self, params: collections.abc.Iterable[torch.Tensor] | collections.abc.Iterable[dict[str, typing.Any]] | collections.abc.Iterable[tuple[str, torch.Tensor]], lr: float = 0.001, weight_decay: float = 0.1, momentum: float = 0.95, nesterov: bool = True, ns_coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315), eps: float = 1e-07, ns_steps: int = 5, adjust_lr_fn: str | None = None) -> None
== torch.optim.Adafactor.__init__
 (self, params: collections.abc.Iterable[torch.Tensor] | collections.abc.Iterable[dict[str, typing.Any]] | collections.abc.Iterable[tuple[str, torch.Tensor]], lr: float | torch.Tensor = 0.01, beta2_decay: float = -0.8, eps: tuple[float | None, float] = (None, 0.001), d: float = 1.0, weight_decay: float = 0.0, *, foreach: bool | None = None, maximize: bool = False) -> None
== torch.autograd.graph.saved_tensors_hooks.__init__
 (self, pack_hook: collections.abc.Callable[[torch.Tensor], typing.Any], unpack_hook: collections.abc.Callable[[typing.Any], torch.Tensor]) -> None
== torch.finfo: kelas; contoh torch.finfo(torch.bfloat16).eps = 0.0078125

== torch.distributed.init_process_group
 (backend: str | None = None, init_method: str | None = None, timeout: datetime.timedelta | None = None, world_size: int = -1, rank: int = -1, store: torch.distributed.distributed_c10d.Store | None = None, group_name: str = '', pg_options: object | None = None, device_id: torch.device | int | None = None, _ranks: list[int] | None = None, enable_reconfigure: bool = False) -> None
== torch.distributed.device_mesh.init_device_mesh
 (device_type: str, mesh_shape: tuple[int, ...], *, mesh_dim_names: tuple[str, ...] | None = None, backend_override: dict[int | str, str | torch._C._distributed_c10d.Backend.Options | tuple[str, torch._C._distributed_c10d.Backend.Options]] | None = None) -> torch.distributed.device_mesh.DeviceMesh
== torch.distributed.all_reduce
 (tensor: torch.Tensor, op: torch.distributed.distributed_c10d.ReduceOp | torch._C._distributed_c10d.ReduceOp.RedOpType = <RedOpType.SUM: 0>, group: torch.distributed.distributed_c10d.ProcessGroup | None = None, async_op: bool = False, *, config: object | None = None) -> torch.distributed.distributed_c10d.Work | None
backend gloo tersedia: True | nccl tersedia: False

== torchrun (python -m torch.distributed.run) opsi:
   ['--nnodes'] default = '1:1'
   ['--nproc-per-node', '--nproc_per_node'] default = '1'
   ['--rdzv-backend', '--rdzv_backend'] default = 'static'
   ['--rdzv-endpoint', '--rdzv_endpoint'] default = ''
   ['--standalone'] default = False
   ['--max-restarts', '--max_restarts'] default = 0
   ['--start-method', '--start_method'] default = 'spawn'
   ['-m', '--module'] default = False
   ['--log-dir', '--log_dir'] default = None
   ['--node-rank', '--node_rank'] default = 0
   ['--master-addr', '--master_addr'] default = '127.0.0.1'
   ['--master-port', '--master_port'] default = None

accelerate 1.16.0
== accelerate.Accelerator.__init__
 (self, device_placement: 'bool' = True, split_batches: 'bool' = <object object at 0x00000243331A0330>, mixed_precision: 'PrecisionType | str | None' = None, gradient_accumulation_steps: 'int' = 1, cpu: 'bool' = False, dataloader_config: 'DataLoaderConfiguration | None' = None, deepspeed_plugin: 'DeepSpeedPlugin | dict[str, DeepSpeedPlugin] | None' = None, fsdp_plugin: 'FullyShardedDataParallelPlugin | None' = None, torch_tp_plugin: 'TorchTensorParallelPlugin | None' = None, megatron_lm_plugin: 'MegatronLMPlugin | None' = None, rng_types: 'list[str | RNGType] | None' = None, log_with: 'str | LoggerType | GeneralTracker | list[str | LoggerType | GeneralTracker] | None' = None, project_dir: 'str | os.PathLike | None' = None, project_config: 'ProjectConfiguration | None' = None, gradient_accumulation_plugin: 'GradientAccumulationPlugin | None' = None, step_scheduler_with_optimizer: 'bool' = True, kwargs_handlers: 'list[KwargsHandler] | None' = None, dynamo_backend: 'DynamoBackend | str | None' = None, dynamo_plugin: 'TorchDynamoPlugin | None' = None, deepspeed_plugins: 'DeepSpeedPlugin | dict[str, DeepSpeedPlugin] | None' = None, parallelism_config: 'ParallelismConfig | None' = None)
Accelerator(cpu=True): device cpu | num_processes 1 | mixed_precision no | DistributedType.NO

transformers 5.27.1
TrainingArguments: jumlah field = 114
nama lama yang TIDAK ada lagi: ['evaluation_strategy', 'warmup_ratio', 'no_cuda', 'overwrite_output_dir', 'logging_dir', 'group_by_length', 'fp8', 'half_precision_backend', 'fp16_backend', 'per_gpu_train_batch_size', 'use_mps_device', 'torchdynamo', 'save_safetensors', 'include_tokens_per_second', 'tpu_num_cores', 'jit_mode_eval', 'use_ipex', 'fp16_opt_level', 'ray_scope', 'push_to_hub_token', 'dispatch_batches', 'split_batches', 'include_inputs_for_metrics']
nama lama yang ternyata MASIH ada: []
ada: ['eval_strategy', 'warmup_steps', 'use_cpu', 'bf16', 'fp16', 'tf32', 'gradient_checkpointing', 'gradient_checkpointing_kwargs', 'fsdp', 'fsdp_config', 'deepspeed', 'ddp_backend', 'torch_compile', 'accelerator_config', 'parallelism_config', 'average_tokens_across_devices']
default: {'per_device_train_batch_size': 8, 'learning_rate': 5e-05, 'lr_scheduler_type': 'linear', 'warmup_steps': 0, 'optim': 'adamw_torch_fused', 'weight_decay': 0.0, 'adam_beta2': 0.999, 'max_grad_norm': 1.0, 'gradient_accumulation_steps': 1, 'bf16': False, 'report_to': 'none', 'seed': 42}
warmup_ratio → TypeError: TrainingArguments.__init__() got an unexpected keyword argument 'warmup_ratio'
== transformers.Trainer.__init__
 (self, model: transformers.modeling_utils.PreTrainedModel | torch.nn.modules.module.Module | None = None, args: transformers.training_args.TrainingArguments | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: 'Dataset | IterableDataset | datasets.Dataset | None' = None, eval_dataset: 'Dataset | dict[str, Dataset] | datasets.Dataset | None' = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.image_processing_utils.BaseImageProcessor | transformers.feature_extraction_utils.FeatureExtractionMixin | transformers.processing_utils.ProcessorMixin | None = None, model_init: collections.abc.Callable[..., transformers.modeling_utils.PreTrainedModel] | None = None, compute_loss_func: collections.abc.Callable | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[torch.optim.optimizer.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None), optimizer_cls_and_kwargs: tuple[type[torch.optim.optimizer.Optimizer], dict[str, typing.Any]] | None = None, preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None)
== Trainer.train
 (self, resume_from_checkpoint: str | bool | None = None, trial: 'optuna.Trial | dict[str, Any] | None' = None, ignore_keys_for_eval: list[str] | None = None) -> transformers.trainer_utils.TrainOutput

== transformers.GPTNeoXForCausalLM.from_pretrained
 (pretrained_model_name_or_path: str | os.PathLike | None, *model_args, config: transformers.configuration_utils.PreTrainedConfig | str | os.PathLike | None = None, cache_dir: str | os.PathLike | None = None, ignore_mismatched_sizes: bool = False, force_download: bool = False, local_files_only: bool = False, token: str | bool | None = None, revision: str = 'main', use_safetensors: bool | None = None, weights_only: bool = True, fusion_config: dict[str, bool | dict[str, typing.Any]] | None = None, disable_mmap: bool | None = None, **kwargs) -> ~SpecificPreTrainedModelType
```

## presisi_dtype.py [dijalankan]

```text
torch 2.16.0+cpu

dtype                  S/E/M          eps        maks  normal terkecil
torch.float32          1/8/23   1.192e-07   3.403e+38        1.175e-38
torch.bfloat16         1/8/7     0.007812    3.39e+38        1.175e-38
torch.float16          1/5/10   0.0009766    6.55e+04        6.104e-05
torch.float8_e4m3fn    1/4/3        0.125         448          0.01562
torch.float8_e5m2      1/5/2         0.25   5.734e+04        6.104e-05
dtype 4-bit/skala yang dikenal torch: ['float4_e2m1fn_x2', 'float8_e8m0fnu']

pembulatan:
  70000      -> fp16 inf | bf16 70144.0
  1e-8       -> fp16 0.0 | bf16 1.0011717677116394e-08
  1 + 2^-8   -> bf16 1.0 | fp16 1.00390625
  257        -> bf16 256.0
  500        -> e4m3fn 448.0 (jenuh di maks 448)
  0.3        -> e4m3fn 0.3125

100 update × 0,001 pada bobot 1,0: bf16 → 1.0000 | fp32 → 1.1000

gradien fp32            : [9.99999993922529e-09, 3.000000106112566e-06, 9.999999747378752e-05]
langsung ke fp16        : [0.0, 2.9802322387695312e-06, 0.00010001659393310547]
× 65536 lalu ke fp16    : [0.0006551742553710938, 0.1966552734375, 6.5546875]
dibagi 65536 lagi (fp32): [9.997165761888027e-09, 3.0007213354110718e-06, 0.00010001659393310547]
```

## hitung_flops.py [dijalankan]

Jalur `math` (attention sebagai matmul eksplisit) memberi rasio (forward+backward)/forward tepat 3,0000. Jalur `flash`
(kernel SDPA fused bawaan CPU) memberi 3,065–3,069 karena backward attention menghitung ulang QKᵀ.
Baris terakhir: mode CLI untuk Llama 2 70B (`--N 70e9 --D 2e12 --peak 312e12 --gpu_jam 1720320 --harga 2`).

```text
== FLOPs terukur vs 6ND (D = token dalam satu batch)
mini (L 2, d 32, V 88, T 32)   math  N=     29,312 D=  512 fwd=      32,243,712 fwd+bwd=      96,731,136 rasio=3.0000 (fwd+bwd)/6ND=1.0742
mini (L 2, d 32, V 88, T 32)   flash N=     29,312 D=  512 fwd=      32,243,712 fwd+bwd=      98,828,288 rasio=3.0650 (fwd+bwd)/6ND=1.0975
                               cek forward: 2·W_matmul·D + 4·L·T·d·D = 2·27,392·512 + 4,194,304 = 32,243,712
d 256, L 4, V 512, T 256       math  N=  3,356,160 D= 1024 fwd=   7,784,628,224 fwd+bwd=  23,353,884,672 rasio=3.0000 (fwd+bwd)/6ND=1.1326
d 256, L 4, V 512, T 256       flash N=  3,356,160 D= 1024 fwd=   7,784,628,224 fwd+bwd=  23,890,755,584 rasio=3.0690 (fwd+bwd)/6ND=1.1586
                               cek forward: 2·W_matmul·D + 4·L·T·d·D = 2·3,276,800·1024 + 1,073,741,824 = 7,784,628,224
GPT-2 small, T 1.024 (meta)    math  N=124,439,808 D= 1024 fwd= 291,648,307,200 fwd+bwd= 874,944,921,600 rasio=3.0000 (fwd+bwd)/6ND=1.1444
                               cek forward: 2·W_matmul·D + 4·L·T·d·D = 2·123,532,032·1024 + 38,654,705,664 = 291,648,307,200

== Rantai biaya (vektor uji lab-biaya-training)
Llama 2 70B : 6ND = 8.4e+23 FLOPs; 1.720.320 GPU-jam A100 (312 TFLOPS) → MFU implisit 0.4347; × $2 = $3,440,640
Llama 3 405B: 6ND = 3.791e+25; H100 989 TFLOPS, MFU 0,40 → 2.662e+07 GPU-jam; $5.324e+07 pada $2; 67.69 hari dengan 16.384 GPU; kartu model 30,84 juta GPU-jam → MFU efektif 0.345
DeepSeek-V3 : 6·N_aktif·D = 3.286e+24; 2.664.000 GPU-jam → 3.426e+14 FLOP/s per GPU = 0.3464 dari 989 TFLOPS (bf16) atau 0.1732 dari 1.978 TFLOPS (FP8)
GPT-3 (hipotetis di A100, MFU 0,40): 3.143e+23 FLOPs; 6.995e+05 GPU-jam; $1,399,038 pada $2
nanochat    : 4.3308e+19 FLOPs dalam 10949 s di 8×H100 → 4.944e+14 FLOP/s/GPU, MFU 0.4999; 24.33 GPU-jam; $72.99 pada $3
6ND = 8.4e+23 FLOPs; MFU implisit = 0.4347; biaya $3,440,640
```

## memori_training.py [dijalankan]

```text
torch 2.16.0+cpu
== 1) aktivasi per lapis: ukur vs rumus fp32 tanpa dropout 64·sbh + 4·a·s²·b (byte)
  manual L4 d256 H8 s128 b4: per lapis   10,510,336 B | rumus   10,485,760 B | selisih +0.23% | per sbh  80.19
  manual L4 d256 H8 s256 b4: per lapis   25,247,744 B | rumus   25,165,824 B | selisih +0.33% | per sbh  96.31
  manual L4 d256 H8 s256 b8: per lapis   50,429,952 B | rumus   50,331,648 B | selisih +0.20% | per sbh  96.19
  manual L4 d512 H8 s256 b4: per lapis   42,024,960 B | rumus   41,943,040 B | selisih +0.20% | per sbh  80.16
  sdpa   L4 d256 H8 s128 b4: per lapis    8,413,184 B | rumus   10,485,760 B | selisih -19.77% | per sbh  64.19
  sdpa   L4 d256 H8 s256 b4: per lapis   16,826,368 B | rumus   25,165,824 B | selisih -33.14% | per sbh  64.19
  sdpa   L4 d256 H8 s256 b8: per lapis   33,652,736 B | rumus   50,331,648 B | selisih -33.14% | per sbh  64.19
  sdpa   L4 d512 H8 s256 b4: per lapis   33,603,584 B | rumus   41,943,040 B | selisih -19.88% | per sbh  64.09

== 2) gradient checkpointing (L 4, d 256, s 256, b 4, attention eksplisit)
  checkpoint=False: tersimpan  105,203,716 B | 0.357 s/langkah | loss 5.9409 (ln 512 = 6.2383) | norma gradien 2.712471
  checkpoint=True : tersimpan    8,407,044 B | 0.436 s/langkah | loss 5.9409 (ln 512 = 6.2383) | norma gradien 2.712471
  memori tersimpan ÷ 12.5; waktu × 1.22

== 3) byte state optimizer per parameter (sesudah satu langkah; fp32)
  AdamW         N=470,528: state  3,764,336 B = 8.0002 B/param | bobot + gradien + state = 16.000 B/param
  SGD-momentum  N=470,528: state  1,882,112 B = 4.0000 B/param | bobot + gradien + state = 12.000 B/param
  Muon+AdamW    N=470,528: state  2,191,440 B = 4.6574 B/param | bobot + gradien + state = 12.657 B/param
  Adafactor     N=470,528: state     34,160 B = 0.0726 B/param | bobot + gradien + state = 8.073 B/param

selesai dalam 12.3 s
```

## scaling_law.py [dijalankan]

```text
== optimum compute-optimal
Hoffmann dibulatkan   C=1e+21: N*=1.824e+09 D*=9.136e+10 D/N=50.08 L*=2.3289 (a = 0.4516)
Hoffmann dibulatkan   C=5.76e+23: N*=3.219e+10 D*=2.982e+12 D/N=92.65 L*=1.9307 (a = 0.4516)
Hoffmann dibulatkan   C=3.8e+25: N*=2.135e+11 D*=2.967e+13 D/N=138.96 L*=1.8165 (a = 0.4516)
Hoffmann nilai TeX    C=1e+21: N*=2.215e+09 D*=7.526e+10 D/N=33.98 L*=2.2954 (a = 0.4565)
Hoffmann nilai TeX    C=5.76e+23: N*=4.031e+10 D*=2.382e+12 D/N=59.08 L*=1.9184 (a = 0.4565)
Hoffmann nilai TeX    C=3.8e+25: N*=2.729e+11 D*=2.321e+13 D/N=85.06 L*=1.8110 (a = 0.4565)
Besiroglu dkk. 2024   C=1e+21: N*=2.778e+09 D*=5.999e+10 D/N=21.59 L*=2.3055 (a = 0.5126)
Besiroglu dkk. 2024   C=5.76e+23: N*=7.225e+10 D*=1.329e+12 D/N=18.39 L*=1.9744 (a = 0.5126)
Besiroglu dkk. 2024   C=3.8e+25: N*=6.187e+11 D*=1.024e+13 D/N=16.55 L*=1.8917 (a = 0.5126)

== kurva isoFLOP C = 1e21, Hoffmann dibulatkan
  N=1e+08: D=1.67e+12 L=2.6198
  N=3e+08: D=5.56e+11 L=2.4344
  N=1e+09: D=1.67e+11 L=2.3400
  N=3e+09: D=5.56e+10 L=2.3363
  N=1e+10: D=1.67e+10 L=2.4160

== model nyata (konstanta dibulatkan; MoE memakai N aktif dan berada di luar cakupan fit dense)
  GPT-3 175B               C=6ND=3.15e+23 D/N=   1.7 L=2.0023 | optimum pada C sama: N*=2.45e+10 L*=1.9541
  Gopher 280B              C=6ND=5.04e+23 D/N=   1.1 L=1.9933 | optimum pada C sama: N*=3.03e+10 L*=1.9357
  Chinchilla 70B           C=6ND=5.88e+23 D/N=  20.0 L=1.9366 | optimum pada C sama: N*=3.25e+10 L*=1.9300
  Llama 2 70B              C=6ND=8.4e+23 D/N=  28.6 L=1.9211 | optimum pada C sama: N*=3.82e+10 L*=1.9172
  Llama 3 405B             C=6ND=3.791e+25 D/N=  38.5 L=1.8190 | optimum pada C sama: N*=2.13e+11 L*=1.8166
  Pythia 12B               C=6ND=2.159e+22 D/N=  25.0 L=2.0932 | optimum pada C sama: N*=7.31e+09 L*=2.0886
  DeepSeek-V3 (37B aktif)  C=6ND=3.286e+24 D/N= 400.0 L=1.8780 | optimum pada C sama: N*=7.07e+10 L*=1.8743

== Kaplan dkk. 2020: L(N) = (N_c/N)^0,076 dengan N_c = 8,8e13 (parameter non-embedding)
  L(N = 1e9) = 2.3756 nat

PF-day = 1e15 × 24 × 3600 = 8.64e+19 FLOPs; anggaran Gopher = 6667 PF-days
```

## evaluasi_checkpoint.py [dijalankan]

Perintah (cmd): `set HF_HUB_OFFLINE=1` lalu `..\..\.work\venv\Scripts\python.exe code\evaluasi_checkpoint.py`.
Bobot 12 checkpoint (12 × 28.143.920 = 337.727.040 byte) sudah ada di cache kursus `.work/cache/hf` dari riset
24 Des 2026; tanpa cache skrip mengunduhnya dari `huggingface.co/EleutherAI/pythia-14m` (cabang `stepN`).
Baris progres "Loading weights" dan peringatan `clean_up_tokenization_spaces` dari transformers dihapus dari salinan ini.

```text
step      0 ( 0.9 s): teks 11.0495 acak 11.0414 selisih -0.0080 | ulangan1 11.0690 ulangan2 11.0610 | induksi 1.0=0.0148 (3.3=0.0136) prev 3.0=0.0415 (2.2=0.0393) | entropi 10.626 | greedy " hydrodynamic fus434991rimination Imagine waited"
step     16 ( 0.8 s): teks 10.9404 acak 10.9509 selisih +0.0105 | ulangan1 11.0517 ulangan2 11.0445 | induksi 1.0=0.0147 (3.3=0.0137) prev 3.0=0.0416 (2.2=0.0396) | entropi 10.627 | greedy " hydrodynamic fus Yamamphetamine ↑ connection sh"
step     64 ( 0.7 s): teks 10.2101 acak 10.2879 selisih +0.0779 | ulangan1 10.9428 ulangan2 10.9379 | induksi 3.2=0.0168 (3.3=0.0152) prev 4.1=0.0476 (2.2=0.0398) | entropi 10.630 | greedy "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
step    128 ( 0.6 s): teks 9.2997 acak 9.5393 selisih +0.2396 | ulangan1 10.8333 ulangan2 10.8428 | induksi 3.2=0.0163 (3.3=0.0140) prev 4.1=0.0520 (2.2=0.0395) | entropi 10.593 | greedy ", the, the, the, the, the, the, the, the"
step    256 ( 0.7 s): teks 7.1860 acak 7.7639 selisih +0.5779 | ulangan1 11.1217 ulangan2 11.1427 | induksi 0.1=0.0141 (3.3=0.0118) prev 5.2=0.0478 (2.2=0.0360) | entropi 9.349 | greedy ",,,,,,,,,,,,,,,,"
step    512 ( 0.7 s): teks 5.3762 acak 7.6773 selisih +2.3011 | ulangan1 11.7091 ulangan2 11.7323 | induksi 5.3=0.0145 (3.3=0.0136) prev 2.2=0.1104 (2.2=0.1104) | entropi 6.756 | greedy " little.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
step   1000 ( 0.7 s): teks 4.4970 acak 7.7645 selisih +3.2676 | ulangan1 12.7460 ulangan2 12.6526 | induksi 4.0=0.0170 (3.3=0.0127) prev 2.2=0.2556 (2.2=0.2556) | entropi 5.667 | greedy " little more than a few of the time, and the oth"
step   2000 ( 0.8 s): teks 4.0010 acak 7.9549 selisih +3.9539 | ulangan1 14.4922 ulangan2 7.7407 | induksi 3.3=0.7653 (3.3=0.7653) prev 2.2=0.6920 (2.2=0.6920) | entropi 5.028 | greedy " lot of the first-time.\n\nThe first-time was a si"
step   4000 ( 0.8 s): teks 3.7633 acak 8.0546 selisih +4.2912 | ulangan1 14.5428 ulangan2 3.9844 | induksi 3.3=0.9128 (3.3=0.9128) prev 2.2=0.7674 (2.2=0.7674) | entropi 4.594 | greedy " very good thing to do with the\n\nThe fact that t"
step  10000 ( 0.7 s): teks 3.6750 acak 8.0187 selisih +4.3436 | ulangan1 14.7598 ulangan2 3.6102 | induksi 3.3=0.8783 (3.3=0.8783) prev 2.2=0.8854 (2.2=0.8854) | entropi 4.421 | greedy " way to get the first time, and the first time, "
step  33000 ( 0.7 s): teks 3.5680 acak 8.0794 selisih +4.5114 | ulangan1 14.9658 ulangan2 3.9180 | induksi 3.3=0.8561 (3.3=0.8561) prev 2.2=0.9074 (2.2=0.9074) | entropi 4.290 | greedy " time of time, and the first time I was able to "
step 143000 ( 0.7 s): teks 3.5198 acak 8.2292 selisih +4.7094 | ulangan1 14.0536 ulangan2 1.8436 | induksi 3.3=0.9463 (3.3=0.9463) prev 2.2=0.9045 (2.2=0.9045) | entropi 4.236 | greedy " number of people who had been in the city, and "
META {"model": "EleutherAI/pythia-14m", "lisensi": "Apache-2.0", "dibuat": "2026-12-25", "skrip": "modules/m16-training-skala/code/evaluasi_checkpoint.py", "pustaka": "torch 2.16.0+cpu, transformers 5.27.1, float32, attn_implementation='eager', CPU", "token_per_langkah": 2097152, "T_teks": 226, "T_induksi": 101, "panjang_ulangan": 50, "vocab_model": 50304, "vocab_tokenizer": 50277, "lnV": 10.825839875788878, "n_param": 14067712, "config": {"hidden_size": 128, "num_hidden_layers": 6, "num_attention_heads": 4, "intermediate_size": 512, "vocab_size": 50304, "max_position_embeddings": 2048}}
JEBAKAN dtype tersimpan = torch.float16, attention eager: loss teks step143000 = nan (float32: 3.5198)
JEBAKAN dtype tersimpan = torch.float16, attention sdpa: loss teks step143000 = 3.5216 (float32: 3.5198)
aset ditulis: D:\Thoriq\Courses\AI Generative\assets\models\checkpoint-training.js (44,666 byte) | total 10.2 s
```

Semua angka identik dengan sidecar riset `research/data/R16-training-skala.json` (`checkpoint_training`), termasuk
teks greedy dan top-5.

## konfigurasi_param.py [dijalankan]

```text
nama           L     d   H     T      V      parameter          rumus  6N FLOPs/token  state 16N     D=20N GPU-jam H100
smoke          2    16   2    16     88          8,256           8256        4.95e+04    0.000GB  1.65e+05     5.74e-09
mini           2    32   2    32     88         29,312          29312        1.76e+05    0.000GB  5.86e+05     7.24e-08
stories260k    5    64   8   512    512        260,032              -        1.56e+06    0.004GB   5.2e+06      5.7e-06
gpt2          12   768  12  1024  50257    124,439,808      124439808        7.47e+08    1.991GB  2.49e+09          1.3
gpt2-medium   24  1024  16  1024  50257    354,823,168      354823168        2.13e+09    5.677GB   7.1e+09         10.6
gpt2-large    36  1280  20  1024  50257    774,030,080      774030080        4.64e+09   12.384GB  1.55e+10         50.5
gpt2-xl       48  1600  25  1024  50257  1,557,611,200     1557611200        9.35e+09   24.922GB  3.12e+10          204
```

## smoke_train_ddp.py [smoke]

```text
perintah: -m torch.distributed.run --standalone --nproc_per_node=2 -m llm_mini.train_ddp --config_path <tmp>\ddp_smoke.json
kunci checkpoint: ['best_val_loss', 'iter_num', 'model', 'model_args', 'optimizer', 'world_size'] | world_size: 2
train.bin belum ada -> prepare_mini: {'train_tokens': 142615, 'val_tokens': 14229, 'sha256_train': '5e971c97ce8247d871d6356af938318a6e0baaaff6b8a0433740f8f91de26ba8', 'vocab_size': 88}
world 2 | backend gloo | micro-batch 8x16 | grad_accum 2 | token/langkah 512
kesetaraan gradien DDP vs batch gabungan: max|selisih| = 5.96e-08 (norma 1.3390)
iter 0: train 4.4851 | val 4.4839
iter 0: loss 4.4910 | lr 3.33e-03 | norm 1.065 | 3,532 token/detik (termasuk evaluasi)
iter 10: train 3.6750 | val 3.6815
iter 10: loss 3.7048 | lr 6.28e-03 | norm 1.065 | 17,281 token/detik (termasuk evaluasi)
iter 20: train 3.3351 | val 3.3367
checksum bobot per rank: ['79.6245023572', '79.6245023572'] | sinkron: True
(stderr: 2 baris peringatan 'Failed to register signal handler' — modul signal Windows tidak punya SIGHUP/SIGQUIT; aman diabaikan)
  [LOLOS] exit 0
  [LOLOS] 2 proses (world 2)
  [LOLOS] selisih gradien < 1e-6
  [LOLOS] loss train turun
  [LOLOS] sinkron: True
  [LOLOS] ckpt.pt dari rank 0
waktu dinding 35.2 s (termasuk antrean slot torch)
```

## fsdp2_smoke.py [smoke]

```text
isinstance FSDPModule: True | tipe parameter: DTensor | placements: (Shard(dim=0),) | elemen lokal rank0: 4128 dari 8256
iter 0: loss rank0 4.2915
iter 1: loss rank0 4.2541
iter 2: loss rank0 4.0988
iter 3: loss rank0 3.9561
iter 4: loss rank0 3.8433
exit 0 | waktu dinding 34.8 s (termasuk antrean slot torch)
```
