"""fig_gmres_eta.pdf (Figure 8): fig_gmres.pdf of the authors with the refractive
index written as eta instead of n in the titles of panels (b) and (c). Only these
two letters are covered; the curves are not touched. Needs pdflatex and poppler.
Not needed any more once the original script writes eta."""
import re, shutil, subprocess, tempfile, pathlib
import numpy as np
from matplotlib.image import imread
F = pathlib.Path(__file__).resolve().parent.parent/"figures"
src = F/"fig_gmres.pdf"
box = subprocess.run(["pdftotext", "-bbox", src, "-"], capture_output=True, text=True).stdout
H = float(re.search(r'page width="[\d.]+" height="([\d.]+)"', box)[1])
n = [tuple(map(float, m)) for m in re.findall(r'xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)">n<', box)]
assert len(n) == 2
with tempfile.TemporaryDirectory() as t:
    subprocess.run(["pdftoppm", "-r", "720", "-png", "-singlefile", src, t+"/a"], check=True)
    im = imread(t+"/a.png")[..., :3].mean(2); tex = ""
    for x0, y0, x1, y1 in n:                              # base line and height of the letter, in points
        rows = np.where((im[int(y0*10):int(y1*10), int(x0*10)+2:int(x1*10)-2] < .5).any(1))[0]/10 + int(y0*10)/10
        top, base = H-rows.min(), H-rows.max()-.1
        tex += (rf"\fill[white] ({x0-.1:.2f}bp,{base-.4:.2f}bp) rectangle ({x1+.3:.2f}bp,{top+.4:.2f}bp);"
                rf"\node[inner sep=0pt,anchor=base west,font=\fontsize{{9bp}}{{9bp}}\selectfont] at ({x0+.3:.2f}bp,{base:.2f}bp) {{$\eta$}};" + "\n")
    shutil.copy(src, t+"/src.pdf")
    open(t+"/f.tex", "w").write(r"\documentclass{standalone}\usepackage{fix-cm,tikz}\begin{document}\begin{tikzpicture}"
        r"\node[inner sep=0pt,anchor=south west] at (0,0) {\includegraphics{src.pdf}};" + tex + r"\end{tikzpicture}\end{document}")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "f.tex"], cwd=t, check=True, capture_output=True)
    shutil.copyfile(t+"/f.pdf", F/"fig_gmres_eta.pdf")
