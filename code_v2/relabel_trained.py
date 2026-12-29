"""fig_trained_gap.pdf (Figure 5): fig_trained.pdf of the authors with the legend entry
"floor of the trunk" replaced by "representation gap", the name used in the paper. The
curves are not touched. Not needed any more once the original script is changed."""
import re, shutil, subprocess, tempfile, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
F = pathlib.Path(__file__).resolve().parent.parent/"figures"; src = F/"fig_trained.pdf"
box = subprocess.run(["pdftotext", "-bbox", src, "-"], capture_output=True, text=True).stdout
H = float(re.search(r'page width="[\d.]+" height="([\d.]+)"', box)[1])
of = re.search(r'xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="[\d.-]+" yMax="([\d.-]+)">of<', box)   # legend entry "floor of the trunk", 7.5 pt
x0, y0, y1 = float(of[1]) - 2.69*7.5, float(of[2]), float(of[3]); x1 = x0 + 65.5
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
with tempfile.TemporaryDirectory() as t:
    shutil.copy(src, t+"/src.pdf"); f = plt.figure(figsize=(3, .3)); f.text(0, .5, "representation gap", fontsize=20); f.savefig(t+"/w.pdf", bbox_inches="tight", pad_inches=0); shutil.copy(t+"/w.pdf", t+"/txt.pdf")
    open(t+"/f.tex", "w").write(r"\documentclass{standalone}\usepackage{tikz}\begin{document}\begin{tikzpicture}"
        r"\node[inner sep=0pt,anchor=south west] at (0,0) {\includegraphics{src.pdf}};"
        rf"\fill[white] ({x0-.5}bp,{H-y1+1}bp) rectangle ({x1+1}bp,{H-y0-1}bp);"
        rf"\node[inner sep=0pt,anchor=west] at ({x0}bp,{H-(y0+y1)/2-.6}bp) {{\includegraphics[width={9.689*7.5}bp]{{txt.pdf}}}};" r"\end{tikzpicture}\end{document}")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "f.tex"], cwd=t, check=True, capture_output=True); shutil.copyfile(t+"/f.pdf", F/"fig_trained_gap.pdf")
