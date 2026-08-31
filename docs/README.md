# Documentation outputs

The editable living-book source is under [`book/`](book/). The repository also
keeps the freshly rendered outputs visible so the author does not need Quarto
installed merely to read the result:

- [HTML book entry point](book/_book/index.html)
- [PDF book](book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)

After changing `.qmd`, `_quarto.yml`, `references.bib`, or another documentation
input, use the **Docs** tab in the local workbench and select **Freshly render
HTML + PDF**. The equivalent automation command is:

```bash
uvx --from quarto-cli==1.10.18 quarto render docs/book
```

A documentation change is incomplete until both canonical output files exist,
are non-empty, and have been inspected. The UI shows both paths and provides
PDF/HTML downloads.
