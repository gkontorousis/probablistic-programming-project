---
name: build-report
description: Edit and compile this repository's research report in the ICML LaTeX format. Use when changing report/report.tex or report/references.bib, adjusting tables or equations, or rebuilding the report PDF.
---

# ICML Report Workflow

Use this workflow for the repository report in `report/`.

## Source and template

- Edit `report/report.tex` for report text and `report/references.bib` for references.
- Keep the official ICML style and bibliography files beside the source. The current report uses `icml2025.sty` and `icml2025.bst`; do not hand-edit conference style files.
- The ICML style controls the two-column page geometry, fonts, headings, and title area. It does not reflow oversized equations, tables, or figures.
- Follow the included ICML example conventions: use standard `table` and `figure` floats with captions, labels, and references where useful. Place table captions above tables.

## Equations and tables

- Break long display equations deliberately with `aligned`, `split`, or another AMS math environment. Keep each line within one column and align related terms for readability.
- Use `\\binom{n}{k}` instead of the legacy `\\choose` command.
- Design tables for `\\columnwidth`. Prefer concise headers, wrapped text columns, and separate numeric columns over scaling a wide table with `\\resizebox`.
- Use `booktabs` rules (`\\toprule`, `\\midrule`, `\\bottomrule`) and avoid vertical rules.
- Keep figures within `\\columnwidth` unless a two-column figure is necessary. Do not add manual page breaks to force layout; let the conference style place content.
- Avoid negative spacing or margin/font changes to make content fit. Rewrite or restructure content instead.

## Compile and inspect

1. Make the source edits.
2. From the repository root, run only:

   ```bash
   ./report/compile.sh
   ```

3. The script writes all LaTeX intermediates under `report/cache/` and copies the finished PDF to `report/report.pdf`. Do not run `pdflatex`, `latexmk`, or BibTeX directly for this report.
4. Inspect the complete build output and `report/cache/report.log`. Fix compilation errors, unresolved citations, and overfull boxes. Underfull boxes can be acceptable when they do not harm the rendered page.
5. If the log identifies an overfull box, map its reported source line to the equation, table, figure, or paragraph. Correct the source layout; do not silence the warning by changing page geometry.
6. Rebuild with the script after each corrective change. Confirm the final script run succeeds and the log has no unresolved citations or unintended overfull boxes.

## References

- Use BibTeX entries in `report/references.bib` and the ICML bibliography style configured in `report/report.tex`.
- Use natbib-compatible citation commands. For a citation with a textual locator, use a natbib form such as `\\citet[Table 4]{jiang}` rather than assuming a generic optional `\\cite` argument works with every style.
- If changing the conference year or style, fetch and inspect the official template instructions first; verify its supported package options and bibliography style rather than reusing options from another venue.
