# LoRA adapters

Drop community YuE2 LoRA files (`.safetensors`) into this folder. They appear in **More Options → LoRA** the next
time the picker is opened; no restart needed. When a render node does the rendering, the files go into the
`loras/` folder of the node instead.

Accepted layouts:

- Hugging Face / upstream YuE2 (`layers.N.self_attn.q_proj.lora_A` / `lora_B`)
- PEFT (`base_model.model.model.layers.N…lora_A.weight`)
- ComfyUI (`…layers.N.self_attn.qkv_proj.lora_down.weight` / `lora_up.weight`, fused q/k/v and gate/up)
- Sound & Vision native (`sound-vision-yue2-native-export-v1`: AR under `text_encoders.model`, NAR under
  `diffusion_model.model`, fused `qkv_proj` / `gate_up_proj` with one `lora_A` and stacked `lora_B`).
  Artist packs that keep that packing under ComfyUI `lora_down` / `lora_up` names (CNZN, MLTNT, CHNSN, QWWL)
  are read the same way.

Sound & Vision v9 bundles such as Industrial v1 require independent scaling of an embedded decoder
companion. OpenSuno marks these bundles as unavailable in the picker.

The built-in catalog under **Models → LoRAs** installs files here and makes them available in the picker.
The [model guide](../docs/MODELS.md#loras) includes the genre sliders, Petts sound adapters, Arabic AR/NAR pairs and Ruach instruments and voices.
Choosing a documented writing adapter fills in its trigger word when available and applies its recommended
settings for strength, writing strength, plan, style influence, composition, weirdness, duration, voice,
audio steps and repetition when specified. **Writing strength** is the planner half on its own (ComfyUI `strength_clip`); **Strength**
is then the sound half (`strength_model`). Without a value of its own, Writing strength follows Strength. Both branches are understood: AR adapters (`self_attn`, `mlp`) change how the model writes the song,
NAR adapters (`nar_self_attn`, `nar_mlp`, `vae2llm`, `llm2vae`) change how it renders the sound. `.pt` / `.pth`
checkpoints are not read; convert them to safetensors first.
