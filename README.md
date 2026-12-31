# Image Studio (Gemini & OpenAI) — Vicuna MCP Plugin

Edit photos into new styles (like Studio Ghibli watercolor art) and generate images directly from Vicuna using **Google Gemini** (`gemini-2.5-flash-image`) or **OpenAI** (`gpt-image-2.6-sunburst`).

Ships as a standalone zero-dependency Rust binary (`vicuna-mcp-image-edit`) for Linux, macOS, and Windows — no Node.js, npm, or runtime setup required.

## Install in Vicuna

1. Open **Vicuna Settings -> Plugins**.
2. Paste `vicuna-app/vicuna-plugin-image-edit` and click **Install**.
3. Open **Image Studio -> Keys** and add at least one API key:
   - **Gemini API Key** (`GEMINI_API_KEY`) — free tier available via [Google AI Studio](https://aistudio.google.com/apikey) (`gemini-2.5-flash-image`).
   - **OpenAI API Key** (`OPENAI_API_KEY`) — uses `gpt-image-2.6-sunburst` via [OpenAI Platform](https://platform.openai.com/api-keys).

When both keys are configured, `provider: "auto"` prefers Gemini and falls back to OpenAI when only an OpenAI key is set.

OpenAI defaults to `gpt-image-2.6-sunburst`, the current detailed-editing tier (same per-token price as `gpt-image-2.6-flare`). Pass `model: "gpt-image-2.6-flare"` for faster iteration at the same price.

## Tools

### `edit_image`
Edit or restyle an existing image on disk.

Parameters:
- `image_path` (required): path to a PNG, JPEG, WebP, or GIF image.
- `prompt` (required): editing instructions.
- `provider` (optional): `"auto"` (default), `"gemini"`, or `"openai"`.
- `output_path` (optional): destination file path (defaults to `~/vicuna/cache/image-edit/`).
- `model` (optional): override the default model (`gemini-2.5-flash-image` or `gpt-image-2.6-sunburst`).
- `size` (optional): OpenAI size (e.g. `"1024x1024"`, `"1536x1024"`, `"1024x1536"`, `"auto"`).

### `generate_image`
Generate a new image from a text prompt.

Parameters:
- `prompt` (required): description of the image to generate.
- `provider` (optional): `"auto"` (default), `"gemini"`, or `"openai"`.
- `output_path` (optional): destination file path (defaults to `~/vicuna/cache/image-edit/`).
- `model` (optional): override the default model.
- `size` (optional): OpenAI size (e.g. `"1024x1024"`, `"1536x1024"`, `"1024x1536"`, `"auto"`).

### `get_image_result`
Collect an image that is still being made.

Parameters:
- `job_id` (required): the id returned by `edit_image` or `generate_image`.

Agents cut long tool calls off (Antigravity after 3 minutes, Codex after 60 seconds by default), and detailed OpenAI images can take longer. So a call waits up to 50 seconds; after that the image keeps being made in the background and the call returns a job id for `get_image_result`. Repeating the same call while it runs joins the running job instead of starting (and paying for) a second image.

`edit_image` and `generate_image` save the resulting image to disk and return:
- a text block with the saved file path and a reminder to call `vicuna-mcp` `show_image` so the image appears in chat, Telegram, Slack, or Discord, and
- an inline MCP `image` content block.

## Example Prompts

- "Convert this photo into Studio Ghibli watercolor anime art"
- "Turn this portrait into a cozy hand-painted storybook illustration with warm sunset lighting"
- "Generate a pixel-art isometric coffee shop in the rain at night"
- "Remove the cluttered background and replace it with a clean studio backdrop using OpenAI"

## Development & Tests

```bash
cargo fmt --check
cargo test
cargo build --release
```

Environment variable overrides for local testing:
- `GEMINI_API_BASE` (default: `https://generativelanguage.googleapis.com`)
- `OPENAI_API_BASE` (default: `https://api.openai.com`)
