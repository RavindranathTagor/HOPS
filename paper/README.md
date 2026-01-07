# IEEE Research Paper - Compilation Instructions

This directory contains the LaTeX source files for the research paper:

**"Hybrid Orbital Lifetime Prediction with Conformal Uncertainty Quantification: A Physics-Informed Machine Learning Approach for Space Traffic Management"**

## Files

- `main.tex` - Main paper document (IEEE conference format)
- `references.bib` - BibTeX bibliography with all citations and hyperlinks

## Requirements

To compile the paper, you need:

1. **LaTeX Distribution:**
   - Windows: MiKTeX or TeX Live
   - Mac: MacTeX
   - Linux: TeX Live

2. **Required LaTeX Packages:**
   - IEEEtran (conference template)
   - hyperref (clickable links)
   - graphicx (figures)
   - amsmath, booktabs, siunitx

3. **Figures:**
   Ensure the following figures are present in the specified paths:
   - `../outputs/novelty_proof/1_Conformal_Calibration.png`
   - `../outputs/publication_experiments/1_Temporal_Generalization.png`

## Compilation

### Method 1: Using pdflatex (Recommended)

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The double `pdflatex` run after `bibtex` ensures all references are resolved correctly.

### Method 2: Using latexmk (Automated)

```bash
cd paper
latexmk -pdf main.tex
```

### Method 3: Using Overleaf

1. Upload `main.tex` and `references.bib` to a new Overleaf project
2. Upload the required figures to the project
3. Set compiler to `pdfLaTeX`
4. Compile

## Output

The compilation will produce:
- `main.pdf` - Final IEEE-formatted research paper
- `main.aux`, `main.bbl`, `main.blg`, `main.log` - Auxiliary files (can be ignored)

## Customization

### Author Information

Edit lines 30-35 in `main.tex`:

```latex
\author{\IEEEauthorblockN{Your Name}
\IEEEauthorblockA{\textit{Your Department} \\
\textit{Your University}\\
City, Country \\
youremail@domain.com}
}
```

### Adding Figures

To add new figures, use:

```latex
\begin{figure}[h]
\centering
\includegraphics[width=0.48\textwidth]{path/to/figure.png}
\caption{Your caption here}
\label{fig:yourlabel}
\end{figure}
```

Reference the figure in text with `\ref{fig:yourlabel}`.

### Adding Citations

1. Add the BibTeX entry to `references.bib`
2. Cite in text using `\cite{citationkey}`
3. Recompile with the full sequence (pdflatex, bibtex, pdflatex, pdflatex)

## Paper Statistics

- **Word Count:** ~7,500 words
- **Pages:** 8 pages (IEEE conference format)
- **Figures:** 2 main figures + tables
- **References:** 25 citations with DOI/URL hyperlinks

## Submission Guidelines

This paper follows **IEEE Conference** format. For journal submission:

1. Change document class to `\documentclass[journal]{IEEEtran}`
2. Adjust abstract length if needed
3. Follow specific journal guidelines for figure formatting

## Troubleshooting

### Missing Figures Error

If you get errors about missing figures, either:
- Run the validation and experiment scripts to generate them
- Comment out the `\includegraphics` lines temporarily

### Bibliography Not Showing

Make sure you run the full compilation sequence:
```
pdflatex → bibtex → pdflatex → pdflatex
```

### Hyperlink Colors

To change hyperlink colors, edit the `\hypersetup` block in `main.tex`:
```latex
\hypersetup{
    colorlinks=true,
    linkcolor=blue,    % Internal links
    urlcolor=cyan,     % URLs
    citecolor=blue,    % Citations
}
```

## License

This paper describes original research. Please cite appropriately if referencing this work.

## Contact

For questions about the methodology or paper, please contact:
[Your email]
