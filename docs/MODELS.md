# Models: download and use

OpenSuno ships no model weights. Everything is downloaded from Hugging Face at a pinned revision and
checked against the SHA-256 in [`model-assets.json`](../config/model-assets.json) (models) and
[`lora-assets.json`](../config/lora-assets.json) (LoRAs). No Hugging Face account or token is needed; all
repositories used are public.

## Packages

| Package | Needed for | Size | Source | Lands in |
|---|---|---|---|---|
| **YuE2 3B** (`bf16`) | Generating songs on a Mac (MLX / Metal) | 7.5 GB | [ahmadw/YuE2-3B-MLX](https://huggingface.co/ahmadw/YuE2-3B-MLX) | `model/bf16/`, `model/8bit/` |
| **YuE2 FTW 4.6B** (`ftw`) | Optional MLX generator with 38 layers and RS x3 v2 audio | 10.1 GB | [Ruach Studio FTW](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B), [decoder](https://huggingface.co/goldhub/YuE2-VAE-RS-x3) | `model/ftw/`, shared tokenizer in `model/8bit/` |
| **YuE2 CUDA BF16** (`cuda-bf16`) | Generating songs on Windows / NVIDIA | 7.8 GB | [m-a-p/YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B), [m-a-p/YuE2-Vae](https://huggingface.co/m-a-p/YuE2-Vae) | `model/cuda/` |
| **YuE2 CUDA FP8** (`cuda-fp8`) | Same files as CUDA BF16, FP8 token generation | shared | same | `model/cuda/` |
| **Cover analysis** (`analysis`) | Covers and remixes of uploaded recordings | 2.8 GB | [m-a-p/SheetSage2](https://huggingface.co/m-a-p/SheetSage2), [m-a-p/MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) | `transcriber/`, `mert/` |
| **Audio input** (`tokens`) | *Continue this recording*; needs Cover analysis | 0.3 GB | [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4) (v9 files) | `tokens/` |

Use the dropdown beside **Create / Cover** to switch generators. YuE2 3B is the Mac default.
Use 3B for existing LoRAs and **Continue This Recording**. The [FTW layer layout](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B/blob/main/INTEGRATION.md) changes the adapter targets.
A connected render node supplies its own list of models.

You need one generator (BF16 on a Mac, CUDA BF16 on Windows). The other packages are optional.
Leave about 20 GB free for weights plus the Python environments.

## Download from the page (recommended)

1. Install and start the Studio (see [README.md](../README.md#install)), then open
   <http://127.0.0.1:7862>.
2. Open **Models** and click **Download** next to each package you want.
3. Wait until the package shows as installed. Downloads run one file at a time, resume after an
   interruption or restart, and a file only replaces the old one after its SHA-256 matches.

When a song is created, the generator is picked in the model selector (**YuE2 3B** by default on a
Mac, **YuE2 CUDA BF16** on Windows). After the download no internet connection is needed to generate.

### With a render node

If the Studio is paired with a render node (**Settings → Rendering**), the **Models** buttons download
on the node, not on the Studio computer. Directly against the node API:

```
curl -X POST -H "Authorization: Bearer $OPENSUNO_NODE_TOKEN" \
  "http://NODE-ADDRESS:7863/v1/models/download?model=bf16"
```

`model` accepts `bf16`, `ftw`, `cuda-bf16`, `cuda-fp8`, `analysis`, `tokens`, a LoRA id from
`config/lora-assets.json`, `loras` (every LoRA), `missing` (everything this machine can use) or `all`.
The same values work against the Studio at `POST http://127.0.0.1:7862/api/models/download?model=`.

## Download by hand

Useful for offline machines or a shared model folder. Install the Hugging Face CLI
(`pip install -U huggingface_hub`), run these from the OpenSuno folder, then restart the Studio. The
files are found by path and size, so they must end up exactly where shown.

```
# YuE2 3B BF16 (Mac)
hf download ahmadw/YuE2-3B-MLX bf16/model.safetensors 8bit/vae.safetensors 8bit/qwen.tiktoken \
  --revision fe0a9050fd658257b486b880422d8872ee1f81e3 --local-dir model

# YuE2 FTW 4.6B (Mac)
hf download ahmadw/YuE2-3B-MLX 8bit/qwen.tiktoken \
  --revision fe0a9050fd658257b486b880422d8872ee1f81e3 --local-dir model
hf download goldhub/YuE2-RS-FTW-4.6B model.safetensors \
  --revision 10499d2518ef77a73deee0a5e161c9993bc62ecf --local-dir model/ftw
hf download goldhub/YuE2-VAE-RS-x3 VAE-RS/YuE2-VAE-RS-x3_v2.safetensors \
  --revision bbe142eb29d7de26b1a9a713dfa723822fdfc6c4 --local-dir model/ftw
mv -n model/ftw/VAE-RS/YuE2-VAE-RS-x3_v2.safetensors model/ftw/vae.safetensors

# YuE2 CUDA BF16 / FP8 (Windows)
hf download m-a-p/YuE2-3B model.safetensors qwen.tiktoken config.json generation_config.json \
  yue2_generation_config.json weights_manifest.json LICENSE THIRD_PARTY_NOTICES.md \
  licenses/SnakeBeta-NVIDIA-MIT.txt licenses/stable-audio-tools-MIT.txt \
  --revision 29b3558dd46954a0cd9021dc76d5c91864a0f1c7 --local-dir model/cuda/backbone
hf download m-a-p/YuE2-Vae model.safetensors config.json weights_manifest.json LICENSE \
  THIRD_PARTY_NOTICES.md licenses/SnakeBeta-NVIDIA-MIT.txt licenses/stable-audio-tools-MIT.txt \
  --revision 9a94e1d0ea9f8087e98f77fa88df4a4068104d2a --local-dir model/cuda/vae

# Cover analysis
hf download m-a-p/SheetSage2 model.safetensors \
  --revision eab522a8168e8b8b8c4856bf8609cd86198f01fe --local-dir transcriber
hf download m-a-p/MERT-v2-FullSong model.safetensors \
  --revision d8ba1c745e733b3908ce6ad16ebeb17ac7600a42 --local-dir mert

# Audio input
hf download Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4 \
  tokenizer_head_joint_v9.safetensors nar_lora_joint_v9.safetensors \
  --revision e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5 --local-dir tokens
```

On a Mac the Studio links `model/bf16/vae.safetensors` and `qwen.tiktoken` to the `model/8bit/`
copies at startup. FTW shares only the tokenizer. To check a file against the manifest: `shasum -a 256 <file>` (macOS) or
`certutil -hashfile <file> SHA256` (Windows).

## LoRAs

LoRAs are small adapters that push YuE2 toward a style (how the song is written) or a sound (how it
is rendered).

- **Models → LoRAs** lists the documented community adapters from
  [`lora-assets.json`](../config/lora-assets.json), including YuE2 instrumental (Mothersuperior v3),
  Old School Hip-Hop, Real-audio decoder v9, and the QTSTRM, TRBDR, MLTNT, CHNSN, QWWL / DRKSF,
  BLGR, CNZN and GRVL artist packs from [becausereasons](https://huggingface.co/becausereasons).
  Downloads go into `loras/`.
- **DreamPop v2** shapes both the writing and the sound. Select it under **Writes** to apply its
  `sv_dreampop` trigger, No Plan, strength 1.0, style influence 1.0 and 32 audio steps.
  [Atomtan Studio model card](https://huggingface.co/atomtanstudio/lora-library#dreampop-v2)
- The 16 **ntc-ai v2 sliders** cover genres and male or female vocal phrasing. Select one
  under **Writes**, keep your own style prompt, and adjust **Writing strength** between 0% and 100%.
  OpenSuno uses the standard distilled LoRA files.
  [ntc-ai model card](https://huggingface.co/ntc-ai/yue2-particle-sliders)
- For James Petts’s **1980s Eurodisco**, **1980s Italo-Disco** and **1980s British Two-Tone Ska**,
  choose the adapter under **Renders** at 100%. Put its trigger (`eurodisco`, `italodisco` or
  `twotone`) first in the style prompt. [James Petts’s releases](https://huggingface.co/jamespetts)
- **Arabic Instrumental** and **ArabMaqamRock x Instrumental** each use a pair. Choose the AR file under
  **Writes** and the matching NAR file under **Renders**, both at 100%. For ArabMaqamRock, match the
  blend value on both files (a0.1, a0.15 or a0.2). [Arabic Instrumental](https://huggingface.co/akbargherbal/arabic-instrumental-yue2-lora)
  · [ArabMaqamRock blends](https://huggingface.co/akbargherbal/arabmaqamrock-blend-yue2-lora)
- Under **Writes**, the **Ruach Studio** collection offers five duduk checkpoints, four shofar
  checkpoints and six vocal timbres. Select one checkpoint per song. The instrument cards start at
  50% writing and 100% sound, and the vocal cards start at 45% writing and 35% sound.
  [Ruach Studio model card](https://huggingface.co/goldhub/Ruach_Studio_LoRAs)
- **Sydney Vocal v1** and **Dainius Vocal v2** are manual Civitai downloads. After signing in,
  download each version’s `.32.fp16.safetensors` file and place it in `loras/`. In **Renders**,
  choose the voice and put its trigger first in the style prompt. Sydney uses `sydney_vocal`
  and Dainius uses `dainius_vocal`. [Sydney](https://civitai.com/models/3005358) · [Dainius](https://civitai.com/models/3015443)
- Any other YuE2 LoRA in `.safetensors` (Hugging Face, PEFT, ComfyUI or Sound & Vision layout) can be
  dropped into `loras/` by hand. It appears in the picker the next time it opens. See
  [`loras/README.md`](../loras/README.md).

To use one, open **More Options** when creating a song:

- **Writes** (the style LoRA): choosing a documented adapter fills in its recommended strength, plan
  and style influence, plus voice, audio steps and repetition when the card specifies them. Its trigger word (for example `mltnt` or `sv_oldschoolhiphop`) should start
  the style line.
- **Strength and Writing strength:** Strength scales the whole adapter. Artist packs document the
  planner (ComfyUI `strength_clip`) and the decoder (`strength_model`) apart, so choosing a card that needs
  them different, such as CNZN Notte at 50% writing / 100% sound, fills in **Writing strength** and Strength
  then means the sound half. Writing strength shows "Same" and follows Strength until you move it; its reset
  button hands it back. Keep it at or below 100%: above that the vocal collapses on these adapters.
- **Renders** (the sound LoRA): for sound-only adapters such as the Real-audio decoder v9. It stacks
  with the Writes LoRA.

On covers the writing half of a style LoRA is dropped after the arrangement step so the melody is
not rewritten into a loop; only its sound half, if it has one, stays. Details are in
[FEATURES.md](FEATURES.md).

## Licenses

All model weights above are **CC BY-NC 4.0 (non-commercial)** unless the model card says otherwise;
read each model card before using them, or music made with them, commercially. Each LoRA carries its
author's license on its Hugging Face page. OpenSuno's own code is MIT (see [LICENSE](../LICENSE)); that does not relicense the
models. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
