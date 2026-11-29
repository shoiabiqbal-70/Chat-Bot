# Development and Git workflow

Start with the notebooks in order: `01_extraction.ipynb`,
`02_chunking.ipynb`, `03_embeddings_retrieval.ipynb`, and
`04_answering.ipynb`. Record useful outputs, but clear credentials and
personal data before committing notebooks. The answering notebook needs
configured providers and an indexed document.

Once the pipeline works, run the API tests and exercise the corresponding
endpoint through `/docs` or an HTTP client. The offline test suite is:

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp data/pytest_tmp
```

Use `main` for reviewed, working releases. Create one branch per feature from
the branch that will receive its pull request; use `main` once it contains the
reviewed application. Examples: `feature/ingestion`,
`feature/ask-endpoint`, `feature/evals`, and `feature/guardrails`. Keep each
commit focused on one coherent change, with a descriptive imperative message.
Tests should accompany the behavior they verify. Open a pull request with
the test results and merge completed features into `main` after review.
Preserve the actual development history; do not create retrospective commits
that claim work happened in a different order.

Before each commit, check **both** unstaged and staged changes:

```powershell
git status --short
git diff
git diff --cached --stat
git diff --cached
```

Stage explicit paths. `git commit` records everything already staged, even
files omitted from the latest `git add` command. Do not commit `.env`, API
keys, passwords, provider tokens, local uploads, or notebook outputs that
contain credentials. Copy `.env.example` to `.env` for local configuration;
`.env` is ignored. If a secret is ever committed or pushed, revoke and rotate
it immediately. Removing it in a later commit does not make the old value
private.

Before requesting review, confirm the branch contains only intended changes:

```powershell
git status
git log --oneline main..HEAD
git diff --stat main...HEAD
```
