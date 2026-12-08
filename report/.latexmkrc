# Build the PDF with pdflatex and keep going when the body runs past page 4:
# the page check in report.tex then stops the build with an error, but only
# after the bibliography and the cross-references are resolved, so the PDF
# shows where the body ends. The exit status stays non-zero.
$pdf_mode = 1;
$force_mode = 1;
$pdflatex = 'pdflatex -interaction=nonstopmode %O %S';
