# Deployment

The application runs as a Docker container on Hugging Face Spaces:
https://huggingface.co/spaces/saoussen1985/agentic-rag-assistant

Deployment is automatic: every push to the `main` branch of the GitHub repository
(usually a merged pull request) updates the Space.

```mermaid
flowchart LR
    pr["Push to main<br/>(merged pull request)"] --> action["GitHub Action<br/>deploy-space.yml"]
    manual["Run workflow<br/>by hand"] --> action
    action -- "copies the files<br/>(except .git, .github)" --> space["Hugging Face Space"]
    space --> build["Docker build<br/>dependencies, models, code"]
    build --> run["Container starts<br/>streamlit on port 7860"]
    run --> users(["Users"])
```

## Platform

| Item | Value |
|------|-------|
| Host | Hugging Face Spaces, Docker SDK |
| Hardware | CPU basic: 2 vCPU, 16 GB RAM, no hardware fee |
| Account | Hugging Face PRO (paid monthly subscription): required to create a Docker Space, even on free hardware |
| Port | 7860 (`app_port` in the README header) |
| Storage | Not persistent: nothing is kept between restarts, which the app does not need |

In a local test of the image, the container used about 2 GB of RAM to answer one
question, and every open session adds its own vector store. Free hosts such as Streamlit
Community Cloud allow about 2.7 GB, which leaves too little room; the 16 GB of a CPU
basic Space leave plenty, which is why this platform was chosen.

## How it works

### 1. The GitHub Action

[`.github/workflows/deploy-space.yml`](../.github/workflows/deploy-space.yml) runs on
every push to `main`, and can also be started by hand from the repository's **Actions**
tab (**Run workflow**). It uses the official
[`huggingface/hub-sync`](https://github.com/huggingface/hub-sync) action, which:

- copies every file of the repository to the Space, except `.git/` and `.github/`;
- deletes from the Space the files that no longer exist in the repository, so the Space
  is always an exact copy of `main`.

### 2. The Space configuration

Hugging Face reads the YAML header at the top of [`README.md`](../README.md):
`sdk: docker` tells it to build the `Dockerfile`, and `app_port: 7860` where the app
listens. The title, emoji and colors are shown on the Space page.

### 3. The Docker build

The [`Dockerfile`](../Dockerfile) builds the image in three steps, from the slowest to
change to the fastest, so a code change rebuilds only the last step:

1. **Dependencies**: PyTorch from its CPU-only index (the default Linux build includes
   several GB of GPU libraries that a CPU Space cannot use), then `requirements.txt`.
2. **Models**: [`scripts/download_models.py`](../scripts/download_models.py) downloads
   the language model, the embedding model and the moderation model into the image.
   The app then starts without downloading anything, even after the Space wakes up.
3. **Code**: the application files, then `streamlit run app.py` on port 7860.

The app runs as a non-root user (id 1000), as Spaces require. Files that are not
needed in the image (`.env`, tests, caches, the virtual environment, screenshots) are listed in
[`.dockerignore`](../.dockerignore).

### 4. The Streamlit settings

[`.streamlit/config.toml`](../.streamlit/config.toml) is part of the image. Three of its
settings matter for the deployment:

- `headless = true`: the container has no browser to open.
- `maxUploadSize = 10`: the upload limit of the widget, in MB, equal to `MAX_FILE_SIZE_MB`.
- `enableXsrfProtection = false`: the Space shows the app inside an iframe of
  huggingface.co, where browsers block Streamlit's XSRF cookie, so every upload would
  fail with "403". This protection guards signed-in sessions, and the app has none.

It also hides error details from users (`showErrorDetails = "none"`) and turns off
Streamlit's usage statistics.

## First-time setup

These steps were done once; they are only needed to deploy to a new Space.

1. **Create the Space** on huggingface.co (**New Space**): SDK **Docker**, template
   **Blank**, hardware **CPU basic**, visibility **Public**.
2. **Create an access token** (Hugging Face **Settings > Access Tokens > Create new
   token**): type **Fine-grained**, preset **Custom**. Under **Repositories permissions**,
   select the Space and tick **Read contents of selected repos** and **Write
   contents/settings of selected repos**. Leave every user and organization permission
   unticked: the token can then only update this Space. Use a new token, not the one of
   a local `.env` file. Copy its value at once: Hugging Face shows it only once (if it
   is lost, use **Invalidate and refresh** to get a new value).
3. **Add the token to GitHub**: repository **Settings > Secrets and variables > Actions
   > New repository secret**, named `HF_TOKEN`.
4. **Point the workflow to the Space**: `huggingface_repo_id` in
   `.github/workflows/deploy-space.yml` (here `saoussen1985/agentic-rag-assistant`).
5. **Deploy**: merge into `main`, or run the workflow by hand.
6. **Check** that the workflow run is green in the GitHub **Actions** tab, then that
   the Space shows **Running**, and test the app (see below).

Never write the token in a file or a commit: it only lives in the GitHub secret.

## Configuration on the Space

Every setting of the app has a default value (see the
[README](../README.md#configuration)), so the Space needs no configuration. To change
one, add it as a **variable** in the Space **Settings > Variables and secrets**, for
example `LOG_LEVEL = DEBUG`; the Space restarts with the new value.

If you change a model (`LLM_MODEL`, `EMBEDDING_MODEL`, `MODERATION_MODEL`) this way,
the new model is not part of the image: it is downloaded when first used.

If you change `MAX_FILE_SIZE_MB`, also add `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` with the
same value, so the upload widget accepts the new size.

## Monitoring

- **Build and container logs**: the **Logs** button on the Space page. The app's logs
  look like this:

  ```
  2026-12-22 13:52:00,002 INFO     agentic_rag.app: Indexed hr.txt: 1 chunk(s) in 0.2 s
  2026-12-22 13:52:26,088 INFO     agentic_rag.app: Answered in 25.3 s (route=documents, rewritten=False, passages=1, cited=1, retries=0, hidden=2)
  ```

- **Errors reported by users**: the app shows a short message with an error id, such
  as `(error id: 4bdfc3da)`. Search that id in the logs to find the full error.
- **Deployments**: each run of the workflow is listed in the GitHub **Actions** tab.

## Checking a deployment

After each deployment, on the Space page (not only locally, since some problems only
appear inside the Space's iframe):

1. The status badge shows **Running**.
2. Upload a PDF or a CSV: it is listed in the sidebar, without a "403" error.
3. Ask a question about it: the answer shows its sources and "How I answered".
4. Ask a follow-up ("And in 2023?"): "How I answered" shows how the rewriter
   understood it.

## Updating and rolling back

- **Update**: merge a pull request into `main`; the Space rebuilds within a few minutes.
- **Roll back**: revert the faulty change, with the **Revert** button of its pull request
  on GitHub, or with `git revert` and a push to `main`. The workflow copies the previous
  version back to the Space.

## Sleep

On free hardware, a Space goes to sleep after a period without visitors. The next
visit wakes it up; the first page takes a little longer while the container starts.
Open the app once before a demonstration.

## Running the same image locally

```bash
docker build -t agentic-rag-assistant .
docker run -p 7860:7860 agentic-rag-assistant
```

Then open http://localhost:7860. This is the exact image the Space runs, so it is the
best way to test a change to the `Dockerfile` before deploying it. The image takes about
6 GB of disk space.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---------|--------------|------------|
| The workflow fails at the sync step | `HF_TOKEN` secret missing, expired, or without write access to the Space | Create a new token and update the secret |
| The Space shows a build error | A dependency or the model download failed | Read the build logs; build the image locally to reproduce |
| The Space runs but the page never loads | The app does not listen on port 7860 | Check `app_port` in the README header and the `CMD` of the `Dockerfile` |
| The Space restarts or stops with a memory error | A larger model was set in `LLM_MODEL`, or many sessions are open at once | Go back to the default model, or choose larger hardware |
| Uploads fail with "Request failed with status code 403" | The browser blocks Streamlit's XSRF cookie inside the Space's iframe | Keep `enableXsrfProtection = false` in `.streamlit/config.toml` |
| The Space settings changed after a sync | The README header was edited or removed | Restore the header at the top of `README.md` |
