# Chaos (AIP) submission checklist

Checked on 2026-12-09 against the AIP author instructions (general and Chaos-specific), the Chaos editorial policies, publication charges, research data policy, authorship/CRediT policy and AI policy. The guidelines were fetched again after typesetting, and nothing had changed.

Sources:
- https://pubs.aip.org/pages/author-instructions (general and "Chaos (CHA)" sections)
- https://pubs.aip.org/aip/cha/pages/policies
- https://pubs.aip.org/aip/cha/pages/charges
- https://pubs.aip.org/aip/cha/pages/about
- https://publishing.aip.org/resources/researchers/open-science/research-data-policy/
- https://publishing.aip.org/resources/researchers/policies-and-ethics/authors/
- https://publishing.aip.org/resources/researchers/policies-and-ethics/ai-policy/
- https://publishing.aip.org/resources/researchers/rights-and-permissions/sharing-content-online/

## What Chaos requires and where the manuscript stands

| Requirement (source) | Status |
|---|---|
| Article type: Regular Article, no length limit (policies). Fast Track is for ≤5,750 words and "most novel, high-impact" work, so it doesn't fit | Submit as Regular Article |
| One compiled PDF at initial submission, figures embedded (general) | `paper/manuscript.pdf`, 15 pp |
| Word or LaTeX source (general) | REVTeX 4.2, `aip,cha,reprint` |
| Good American English (general, policies) | British spellings fixed (neighbor, analog, analyze) |
| Lead paragraph for non-specialists, set in bold by the journal (CHA) | Present (`quotation` block after the abstract) |
| Abstract: one paragraph, ≤250 words, no displayed equations, footnotes, references, graphics or tables (general) | ≈239 words, compliant |
| Order: title, authors, affiliations, abstract, text, conclusion, supplementary material, acknowledgments, author declarations, data availability, appendixes, references (general) | Compliant. Discussion renamed "Discussion and conclusions". No acknowledgments or supplementary material |
| All pages numbered consecutively (general) | Fixed: page numbers were missing, now 1–15 |
| Displayed equations punctuated and numbered on the right (general) | Fixed: 4 unnumbered displays now numbered |
| Multi-line equations: operator at start of the next line (general) | Checked, compliant |
| × not center dot except scalar products (general) | Only scalar products use a dot |
| Solidus for fractions in text (general) | Fixed: in-line fractions now use "/"; large displayed fractions kept built-up, as in published Chaos articles (production restyles them) |
| No footnotes in the text (general) | None |
| Figures embedded, captioned, cited and numbered in order; parts labelled (a), (b) (general) | Compliant (Figs. 1–5, all panels labelled) |
| Figure text ≥8 pt, lines ≥0.5 pt, 300 dpi for colour (general) | Labels 8.5–9 pt, lines ≥0.5 pt. PNGs drawn at 6.69 in (the AIP two-column maximum, 17 cm), 2007 px = 300 dpi, RGB (pre-submission audit) |
| Figure labels: first word of each phrase capitalized, quantity symbols italic, units after a slash (graphics) | Fixed in the audit: sentence case on all axis labels, titles and legends; "Largest spread in a cluster / rad" |
| Colours must reproduce in black and white; colour online is free (graphics) | Fixed in the audit: every colour series also has its own marker (circles, squares, triangles, diamonds); captions name the markers. Checked in grayscale |
| Production files at acceptance: colour figures as 300 dpi TIFF/EPS/PS, RGB (graphics) | Not needed for the first submission (PNG is accepted, embedded in the PDF). Export TIFFs from `make_figures.py` at acceptance |
| Alt text for every figure, separate .txt/.docx, "Figure 1: …" (general; required at revision) | `paper/alt_text.txt`, 35–41 words each, one summary per figure |
| Appendix headings descriptive, labelled A, B (general) | "Appendix A: Numerical methods", "Appendix B: Beyond phase oscillators" |
| References numbered, with authors, journal, volume, page, year; all cited (general) | 74 references, all cited, in citation order. Audit: 70 checked against Crossref (title, journal, volume, pages, year) and Ochab–Góra against the publisher page; the Strogatz and Kuramoto textbooks and Toulouse 1977 (not in Crossref) are standard classics, not looked up; Finsler year corrected to 1936; serial comma added before "and" in 38 author lists (AIP style) |
| Conflict of interest statement, even if none (general) | Present |
| Ethics approval statement (only for human/animal research) (general) | Not applicable |
| CRediT author contributions (general, authorship policy) | Present, both authors |
| Data availability statement, AIP template (general, data policy) | **Present but currently false: the repository is private (see "Before you submit", item 1)** |
| Dataset citation: creator, year, title, publisher, identifier (data policy) | Ref. 72 updated to the AIP format and the current title. Add the DOI if you archive on Zenodo |
| Full surnames for indexing (general) | Compliant |
| No page or colour charges; open access optional at USD 3,800 (charges) | Choose subscription (free) in the form |
| arXiv preprint allowed before submission (sharing policy) | Optional |
| Disclose any previous submission to another journal (policies) | Cover letter says none. Confirm this is true |
| AI-use disclosure in Methods if AI was used for analysis, designing or conducting experiments, or extracting/synthesizing information; give tool name, version, maker, use and reason (AI policy) | **Your decision (see "Before you submit", item 2)** |
| Highlight image (8.0139 × 6.2739 in, ≥300 dpi; recommended with the revised submission) (general) | Not needed now. Fig. 1 is used if none is given |
| Sign the License to Publish at submission (policies) | Do it in the submission system |

## Before you submit

1. **Data availability (blocking).** The statement says the code and data are openly available on GitHub, but the repository is private. Either make it public, or archive a release on Zenodo and put the DOI in the statement and in Ref. 72 (AIP's preferred form). Before making it public, remove `paper/theory.tex` and `paper/literature_check.md`, clear the temporary paths and warnings in notebook 09, and pin `requirements.txt` (review 4, M1).
2. **AI-use disclosure.** AIP allows AI help with writing without disclosure. If AI tools were used for analysis, designing or running the numerical experiments, or literature synthesis, AIP asks for a paragraph in the Methods (Appendix A) that names the tool, version and maker, and says what it was used for and why. The authors remain responsible for the content.
3. Confirm the cover letter's statement that the paper has not been submitted to another journal before.
4. Optional: choose 3–5 suggested reviewers, with no conflicts, for the form. Possible candidates from the reference list: H. Hong, R. Delabays, F. Sorrentino, F. Pasqualetti, H. Kori, D. Witthaut, C. Kuehn.

## Submitting

- System: Chaos Peer X-Press, http://chaos.peerx-press.org/cgi-bin/main.plex (corresponding author: Angel Meera).
- Upload: `manuscript.pdf` (compiled, figures embedded), `manuscript.tex` and the five figure PNGs from `results/` (source files are needed at the latest on acceptance), the cover letter, and `alt_text.txt`.
- Form: article type Regular Article; open access: no (subscription, free); suggested reviewers (optional); License to Publish (sign electronically).
- Speed reported by Chaos for 2025: average 31 days to first decision, 107 days to acceptance, 130 days to publication (https://pubs.aip.org/aip/cha/pages/about).
