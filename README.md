# AI Property Video Generator

A recruiter-friendly Python application that turns property facts and 4–8 photos
into a 20–40 second promotional MP4. It supports deterministic templates,
optional fact-checked LLM copy, narration, background music, and a Streamlit UI.
The pipeline is designed to degrade cleanly when network services or media inputs fail.

```mermaid
flowchart LR
  I[Property JSON + images] --> V[Validation]
  V --> S[Template or LLM script]
  S --> F[Fact checks + length limits]
  F --> O[Scenes and overlays]
  O --> A[Narration + music]
  A --> M[MoviePy MP4]
```

## Dataset Attribution

The bundled house images come from the [Houses Dataset](https://github.com/emanhamed/houses-dataset)
by Eman Ahmed and Mohamed Moustafa. Please cite their paper when using the dataset:

> Ahmed, E. H. and Moustafa, M. (2016). *House Price Estimation from Visual and
> Textual Features*. Proceedings of the 8th International Joint Conference on
> Computational Intelligence (IJCCI 2016), 62–68.
> DOI: [10.5220/0006040700620068](https://doi.org/10.5220/0006040700620068).

---

## Generating the Video

Build a silent promotional MP4 directly from property data and images:

```bash
# House 1 (Maple Residency)
python main.py --data input/samples/house_1/property.json --images input/samples/house_1/images

# House 2 (Cedar Park Villa)
python main.py --data input/samples/house_2/property.json --images input/samples/house_2/images
```

### Video Options & Flags

- `--out <path>`: Destination MP4 file (defaults to `output/<slug>.mp4`, e.g. `output/maple_residency.mp4`).
- `--size 720p|1080p`: Video resolution — `720p` (1280×720, default) or `1080p` (1920×1080).
- `--fps <int>`: Render frame rate (default: `24`).
- `--no-video`: Generate and save the scene plan only without rendering MP4.

```bash
# Render in 1080p at 30 fps to custom output
python main.py --data input/samples/house_1/property.json --images input/samples/house_1/images --size 1080p --fps 30 --out output/high_res.mp4

# Skip video generation, inspect plan only
python main.py --data input/samples/house_1/property.json --images input/samples/house_1/images --no-video
```

## Usage

### 1 — Activate the virtual environment

```bash
# Windows (PowerShell)
cd property-video-generator
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

### 2 — Generate Script from a JSON File (Template Mode)

```bash
python main.py --data input/property.json
```

Custom script output path:

```bash
python main.py --data input/property.json --script-out output/my_script.json
```

Point to a different images directory:

```bash
python main.py --data input/property.json --images path/to/images
```

### 3 — LLM Mode (Auto-Enabled when API Key is Present)

Copy `.env.example` to `.env` and set your API key:

```bash
cp .env.example .env
```

```env
# Primary LLM provider
LLM_API_KEY=your_key_here
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1

# Optional Fallback provider (e.g. OpenRouter, Groq, local endpoint)
LLM_FALLBACK_API_KEY=your_fallback_key
LLM_FALLBACK_MODEL=openrouter/auto
LLM_FALLBACK_BASE_URL=https://openrouter.ai/api/v1
```

- **Automatic LLM Mode**: If `LLM_API_KEY` is set in `.env`, LLM mode is used automatically.
- **Force Template Mode**: Use `--no-llm` to force template generation even when an API key is configured.
- **Explicit Flag**: `--use-llm` is supported as an explicit alias.
- **Custom Script Priority**: Any `custom_script` provided in `property.json` always takes precedence for the scenes it covers.

```bash
# Automatic LLM mode (when LLM_API_KEY is in .env)
python main.py --data input/property.json

# Force template mode even if LLM_API_KEY is configured
python main.py --data input/property.json --no-llm
```

### 4 — Enter details interactively

```bash
python main.py --interactive
```

Features are entered one per line; press **Enter** on a blank line to finish.
Press **Ctrl+C** at any time to cancel cleanly (exits with code 130).

### 5 — Run the Streamlit Web UI

Launch the interactive web interface:

```bash
streamlit run app.py
```

Features:
- Fill in property details or load bundled sample data with one click.
- Upload 4–8 photos with real-time thumbnail gallery and validation alerts.
- Toggle AI Script generation, voiceover narration, and background music.
- Multi-stage progress tracking (validation, script, audio, rendering).
- In-browser MP4 video preview, scene storyboard table, and one-click downloads.

### 6 — Run tests

```bash
pytest tests/ -v
```

### 7 — Rebuild sample deliverables

```bash
python make_samples.py
```

This regenerates the files in [`samples_output/`](./samples_output/) and probes
each MP4 with [`tools/verify_video.py`](./tools/verify_video.py). LLM output is
optional; the command records a skip or template fallback when no working key is
available.

### Command-line flags

| Flag | Purpose |
|---|---|
| `--data PATH` | Property JSON input (required unless `--interactive` or `--check`) |
| `--images PATH` | Image directory; defaults to `input/images` |
| `--use-llm` / `--no-llm` | Enable LLM copy or force deterministic templates |
| `--script-out PATH` | Write the scene plan JSON |
| `--out PATH` | Destination MP4 |
| `--no-video` | Generate only the scene plan |
| `--size 720p\|1080p` | Output resolution |
| `--fps INT` | Frame rate |
| `--no-audio` / `--no-music` | Disable all audio or only background music |
| `--music PATH` | Override the background music file |
| `--voice NAME` / `--tts-voice VOICE` | Select the TTS voice |
| `--tts-provider auto\|gemini\|edge` | Select TTS provider |
| `--tts-rate INT` | Adjust edge-tts speech rate as a percentage |
| `--open` | Open the rendered video in the default player |
| `--check` | Check installed dependencies and optional capabilities |

## Architecture and key decisions

- **Template-first** keeps the core workflow deterministic, offline-capable, and
  usable without an API key. LLM mode is an enhancement, not a dependency.
- **Per-scene fact checking** limits blast radius: an invalid generated scene is
  replaced while valid scenes remain intact.
- **MoviePy + Pillow** provide portable compositing, text rendering, transitions,
  and audio mixing while `imageio-ffmpeg` supplies a bundled FFmpeg binary.
- **TTS fallback** prefers configured Gemini TTS, then edge-tts, and preserves a
  usable video if narration or music cannot be synthesized.
- **Blurred-background fill** preserves the source image aspect ratio without
  stretching or black bars.
- **Crossfades and Ken Burns motion** make a short photo sequence feel polished
  without requiring a heavyweight video-editing service.

## How AI is used

The optional LLM receives only the declared property facts and the scene skeleton.
It writes captions and short voiceovers; it does not receive arbitrary files or
an open-ended instruction to invent amenities. Outputs are checked for foreign
numbers, unlisted amenities, banned claims, phone-number narration, caption limits,
and voiceover word limits. One targeted retry is attempted for invalid scenes,
then those scenes fall back individually to templates. The LLM chain is primary
provider -> configured fallback provider -> template.

TTS uses Gemini when selected and configured, with edge-tts as the offline/network
fallback. API keys are never placed in scripts, plans, logs, or sample reports.

## Graceful error handling

| Situation | Behavior |
|---|---|
| Missing property JSON or required field | Clear validation error; no traceback |
| Missing or corrupt image | Warning/error identifies the input; valid images continue when possible |
| LLM timeout, rate limit, or bad response | Retry policy, fallback provider, then template copy |
| Invalid LLM scene | Targeted retry, then per-scene template replacement |
| Gemini TTS unavailable | Warning and edge-tts fallback |
| Music missing or unreadable | Warning; narration/video can continue |
| No audio requested | Silent video is produced intentionally |

## Limitations and future work

The current renderer is optimized for short promotional clips and local files,
not long-form editing. Provider availability, network access, voice availability,
font coverage, and rate limits vary by machine. Future work could add subtitle
export, more aspect ratios, stronger visual quality checks, persistent provider
health metrics, and a fully local TTS option.

## Troubleshooting

- **PowerShell blocks activation:** run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate
  `.\venv\Scripts\Activate.ps1`.
- **`python` uses the wrong interpreter:** activate the venv or run
  `.\venv\Scripts\python.exe`.
- **No internet:** use `--no-llm --tts-provider edge`; template mode remains
  available and music uses the local file.
- **Rate limits:** wait, use `--no-llm`, or configure the fallback provider.
- **Font/glyph warnings:** install a Unicode-capable system font and use plain
  ASCII captions where possible.

---

## How the Script is Generated

The generator converts property facts and images into a structured **ScenePlan**:

1. **Title Scene**: Introduces property name, type, and optional tagline on the first image.
2. **Feature Scenes**: Features are grouped into at most 4 scenes (merging extra features into the last feature scene). Each feature scene pairs with an image.
3. **Price & Location Scene**: Displays formatted price (`₹45,00,000`) and location; spoken voiceover converts prices to natural Indian words (e.g. `"45 lakh rupees"`, `"1 crore 20 lakh rupees"`).
4. **Call to Action (CTA) Scene**: Displays call to action text and contact info. Reuses the first image if images run out.

### AI / LLM Script Generation

When LLM mode is active (default when `LLM_API_KEY` is present):

- **What the AI does**: The AI acts as a professional real estate copywriter, authoring natural, conversational spoken voiceovers and punchy on-screen captions tailored to each scene type. It uses a low temperature (0.3) for high consistency.
- **What information it uses**: The prompt receives **strictly** the declared property facts (`name`, `location`, `price`, `property_type`, `features`, `cta_text`, optional `contact`, optional `tagline`) and the scene skeleton (`title`, `feature`, `price_location`, `cta`). The LLM is never given open-ended creative license to assume or extrapolate facts.
- **How its output is checked**:
  - **Per-Scene Constraints**: Captions stay within 2 lines of 38 characters each. Voiceovers contain exactly two sentences, each at most 14 words and 26 words total; the phone number is never spoken. Sentence two only describes room use, names the property/type/location, or invites a visit.
  - **Fact Checking**: Every generated line is verified by `src/fact_checker.py`. No foreign numbers, unmentioned amenities (e.g. unlisted gym, swimming pool, clubhouse), or prohibited promotional claims (`luxury`, `premium`, `best in class`, `guaranteed`, `RERA approved`, `near metro`) are permitted.
  - **Single Targeted Retry**: If any scenes fail validation or fact checks, the system issues **one** focused retry call providing the LLM with the exact error details (e.g., `"scene 3 contains the number 500 which is not in the input"`), requesting corrections for only the failing scenes.
- **Fallback Behavior & Provider Resilience**:
  - **Provider Hierarchy & Retry**: Requests follow the call order `primary provider -> fallback provider -> template`. On transient errors (HTTP 429, 500, 502, 503, 504, timeout, or network error), the provider is retried ONCE after a short backoff (2s + jitter) before switching to the fallback provider. On authentication errors (HTTP 401/403), it immediately logs a clear warning (`check LLM_API_KEY`) and advances to the fallback provider without retrying.
  - **Per-Scene Fallback**: Whichever provider answers the initial request handles the targeted retry. Only scenes that still fail validation after retry are replaced with deterministic template text; all valid LLM scenes are preserved.
  - **Graceful Format Recovery**: Strips markdown code fences (` ```json `), reasoning `<think>...</think>` tags, and extracts the first balanced `{...}` JSON block if wrapped in conversational text.
  - **Transparent Source Tracking**: The plan records the exact answering provider — `"llm (primary)"`, `"llm (fallback: openrouter)"`, `"template"`, or `"mixed (N of M scenes from llm (primary))"` — in `plan.source` and in `output/script.json`. API keys are never recorded or logged.

### Duration Budgeting
- Per-scene duration follows narration length plus 0.5 seconds of padding. The initial timeline targets about **30 seconds** and remains within **20–34 seconds** when narration fits that budget.
- If needed, TTS is sped up by up to 12% before trimming unused scene padding. Speech is never cut; exceptionally long narration can exceed the target and is reported.

### Background Music
- Music is discovered recursively under `assets/` (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.aac`); `assets/music/background.*` is preferred and `--music PATH` overrides it.
- Narration is the primary track at unity gain. Music is secondary at 0.16 in gaps and 0.07 during speech, with 0.3 second ramps; only music is reduced to preserve narration and prevent clipping.
- The music track loops or trims to the video and fades in over 1 second and out over 1.5 seconds. If one track fails, the available track is exported with one warning.
- The CLI summary and Streamlit settings show the selected music file. If none is available, the run reports `No background music found in assets/`.

### Strict Fact Checking
Every caption and voiceover (whether generated by template or LLM) must pass pure fact checks in `src/fact_checker.py`:
- **No foreign numbers**: Flags any numeric value or currency amount not present in the input.
- **No invented amenities**: Flags any unmentioned amenity keywords (e.g., gym, swimming pool, clubhouse, lift).
- **No banned claims**: Blocks promotional buzzwords (`luxury`, `premium`, `best in class`, `RERA approved`, `near metro`, `guaranteed`, `ROI`) unless they were explicitly present in the input property data.

---

## Property JSON format

```json
{
  "name": "Green Valley 2BHK",
  "location": "Baner, Pune",
  "price": 4500000,
  "property_type": "Apartment",
  "features": ["Pool", "Parking", "24/7 Security", "Modular Kitchen"],
  "cta_text": "Book a site visit today",
  "contact": "+91-00000-00000",
  "tagline": "Your dream home awaits"
}
```

| Field           | Required | Notes                                           |
|-----------------|----------|-------------------------------------------------|
| `name`          | ✓        | Max 120 chars                                   |
| `location`      | ✓        | Max 120 chars                                   |
| `price`         | ✓        | Number (auto-formatted Indian style) or string  |
| `property_type` | ✓        | e.g. Apartment, Villa, Plot                     |
| `features`      | ✓        | List; 3–6 recommended; max 80 chars each        |
| `cta_text`      | ✓        | Max 120 chars                                   |
| `contact`       |          | Optional; warning if absent                     |
| `tagline`       |          | Optional; max 120 chars                         |
| `custom_script` |          | Optional; object with handwritten scene scripts |

Place property images (`.jpg`, `.jpeg`, `.png`, `.webp`) in `input/images/`.
Recommended: 4–8 images at 640×360 or higher.

---

## Sample Data & Hand-Written Custom Scripts

Two sample properties with realistic photos and hand-written scripts are included in `input/samples/`:

- **House 1 (`input/samples/house_1/`)**: *Maple Residency* (Independent House in Sector 150, Noida)
- **House 2 (`input/samples/house_2/`)**: *Cedar Park Villa* (Villa in Sector 62, Noida)

### Running Sample Houses

```bash
# House 1
python main.py --data input/samples/house_1/property.json --images input/samples/house_1/images --script-out output/house_1_script.json

# House 2
python main.py --data input/samples/house_2/property.json --images input/samples/house_2/images --script-out output/house_2_script.json
```

### Optional `custom_script` Field

Properties can optionally specify exact scene copy via `custom_script`:

```json
{
  "custom_script": {
    "title": {
      "caption": "Maple Residency\nIndependent House",
      "voiceover": "Welcome to Maple Residency, an independent house in Sector 150, Noida."
    },
    "features": [
      {"caption": "Spacious kitchen", "voiceover": "Start your day in a spacious kitchen."},
      {"caption": "Comfortable bedroom", "voiceover": "Unwind in a comfortable bedroom."},
      {"caption": "Clean bathroom", "voiceover": "A clean bathroom completes the home."}
    ],
    "price_location": {
      "caption": "₹85,00,000\nSector 150, Noida",
      "voiceover": "Priced at 85 lakh rupees, in Sector 150, Noida."
    },
    "cta": {
      "caption": "Book a site visit today\n+91-00000-00000",
      "voiceover": "Book a site visit today. Contact details are on screen."
    }
  }
}
```

- **Fact-Checked**: Every custom caption and each voiceover sentence is strictly vetted against the property's declared facts. Formatted and spoken price forms (e.g. `₹85,00,000`, `85 lakh rupees`) are recognized.
- **Graceful Scene-by-Scene Fallback**: If any custom line fails the fact check or exceeds layout constraints (captions: max 2 lines × 38 characters; voiceovers: exactly 2 sentences, 14 words per sentence and 26 total), the system automatically falls back to template generation for that scene only and logs an informative warning.
- **Room-Aware Image Mapping**: Features automatically map to matching room images (e.g. kitchen feature to kitchen photo) when tagged photos (`_kitchen.jpg`, `_bedroom.jpg`, `_bathroom.jpg`, `_frontal.jpg`) are present.
