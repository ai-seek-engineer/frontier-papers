# Frontier Papers

Minimal Hugo site for publishing AI paper digests from Markdown files.

## Local Development

```sh
bash scripts/hugo-with-math.sh server
```

Then open the local URL printed by Hugo.

The build wrapper protects TeX formulas from Markdown parsing without changing
the source files. Use it when building the site:

```sh
bash scripts/hugo-with-math.sh --minify
```

To build the static site:

```sh
bash scripts/hugo-with-math.sh --minify
```

The generated files are written to `public/`.

## Content Sections

Create a Markdown file in one of these directories:

```text
content/weekly/
content/research/
```

Use the filename format:

```text
YYYY-MM-DD.md
```

For deep research notes under `content/research/`, descriptive filenames such as `agent-memory-systems.md` are also fine.

Examples:

```text
content/weekly/2026-12-05.md
content/research/agent-memory-systems.md
```

Paste the digest body directly into the file. Do not add frontmatter.

Article titles are generated automatically from the folder and filename:

```text
Weekly · 2026-12-05
Deep Research · agent-memory-systems
```

## RSS Feeds

RSS 2.0 feeds (with full HTML `<content:encoded>` and filename-derived `pubDate`) are generated automatically:

- All content: `/index.xml`
- Weekly only: `/weekly/index.xml`
- Deep Research only: `/research/index.xml`

## Automated Weekly Workflow

See `tools/weekly_digest/README.md` for running or scheduling the automated weekly AI Infra & Agent Engineering paper digest pipeline.

Markdown supports fenced code blocks, Mermaid diagrams, and TeX math in the published Hugo site:

````markdown
```mermaid
flowchart LR
  A[Idea] --> B[Deep Research]
```

Inline math: $E=mc^2$

Block math:

$$
\int_0^1 x^2 dx = \frac{1}{3}
$$
````

## Deployment

The workflow at `.github/workflows/pages.yml` builds the Hugo site and deploys it to GitHub Pages whenever changes are pushed to `main`.

In the GitHub repository settings, configure:

```text
Settings -> Pages -> Build and deployment -> Source: GitHub Actions
```

After that, the normal maintenance flow is:

```text
1. Add a Markdown file under content/weekly or content/research (or run tools/weekly_digest/run.py --push).
2. Commit and push to main.
3. GitHub Actions publishes the updated site.
```
